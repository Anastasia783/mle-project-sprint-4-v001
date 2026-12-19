#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import logging
import os
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from pydantic import BaseModel

logger = logging.getLogger("uvicorn.error")

DATA_DIR = os.getenv("RECS_DIR", "data")
HISTORY_LEN = 50    
ONLINE_SEEDS = 3   
MAX_K = 100          


def _build_index(df, key, value_cols):
    """Индекс над массивами, отсортированными по (key, rank)."""
    df = df.sort_values([key, "rank"], kind="stable")
    keys = df[key].to_numpy()
    uniq, start = np.unique(keys, return_index=True)
    end = np.append(start[1:], len(keys))
    index = {int(k): (int(s), int(e)) for k, s, e in zip(uniq, start, end)}
    arrays = [df[c].to_numpy() for c in value_cols]
    return index, arrays


class Recommender:
    """Хранит офлайн-рекомендации"""

    def __init__(self):
        self.personal_index, (self.personal_tracks,) = {}, (np.array([], dtype="int32"),)
        self.popular = []
        self.similar_index, (self.similar_tracks, self.similar_scores) = {}, (np.array([]), np.array([]))
        self.history = defaultdict(lambda: deque(maxlen=HISTORY_LEN))

    def load_frames(self, personal, popular, similar):
        """personal: user_id, track_id, rank; popular: track_id;
        similar: track_id, similar_track_id, score, rank."""
        self.personal_index, (self.personal_tracks,) = _build_index(personal, "user_id", ["track_id"])
        self.popular = [int(t) for t in popular["track_id"].tolist()]
        self.similar_index, (self.similar_tracks, self.similar_scores) = _build_index(
            similar, "track_id", ["similar_track_id", "score"]
        )

    def load(self, data_dir):
        def path(name):
            p = os.path.join(data_dir, name)
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"Не найден файл {p}. Выполните `python download_data.py` или положите файлы в {data_dir}/"
                )
            return p

        rec = pd.read_parquet(path("recommendations.parquet"), columns=["user_id", "track_id", "rank", "ranker_score"])    
        rec = rec[rec["ranker_score"].notna()].drop(columns="ranker_score")
        popular = pd.read_parquet(path("top_popular.parquet"), columns=["track_id"])
        similar = pd.read_parquet(path("similar.parquet"), columns=["track_id", "similar_track_id", "score", "rank"])
        self.load_frames(rec, popular, similar)
        logger.info("Загружено: %d пользователей с персональными рекомендациями, %d популярных, %d треков",
                    len(self.personal_index), len(self.popular), len(self.similar_index))

    def add_event(self, user_id, track_id):
        self.history[user_id].append(track_id)
        return len(self.history[user_id])

    def get_history(self, user_id):
        return list(self.history[user_id]) if user_id in self.history else []

    def clear_history(self, user_id):
        self.history.pop(user_id, None)
  
    def offline(self, user_id):
        rng = self.personal_index.get(user_id)
        if rng is None:
            return [int(t) for t in self.popular], "offline_popular"
        return self.personal_tracks[rng[0]:rng[1]].tolist(), "offline_personal"

    def online(self, history):
        """Похожие треки на последние; свежие треки весят больше."""
        scores = defaultdict(float)
        for pos, seed in enumerate(reversed(history[-ONLINE_SEEDS:])):
            rng = self.similar_index.get(seed)
            if rng is None:
                continue
            weight = 1.0 / (pos + 1)
            for t, s in zip(self.similar_tracks[rng[0]:rng[1]].tolist(), self.similar_scores[rng[0]:rng[1]].tolist()):
                scores[t] += weight * s
        return [t for t, _ in sorted(scores.items(), key=lambda x: -x[1])]

    def recommend(self, user_id, k):
        history = self.get_history(user_id)
        seen = set(history)
        offline, offline_src = self.offline(user_id)
        offline = [t for t in offline if t not in seen]
        online = [t for t in self.online(history) if t not in seen]

        result, used = [], set()

        def take(items, source):
            for t in items:
                if t not in used:
                    used.add(t)
                    result.append({"track_id": int(t), "source": source})
                    return True
            return False
        
        online_it, offline_it = iter(online), iter(offline)
        while len(result) < k:
            want_online = len(result) % 2 == 0
            first, second = ((online_it, "online_similar"), (offline_it, offline_src))
            if not want_online:
                first, second = second, first
            got = take(first[0], first[1]) or take(second[0], second[1])
            if not got:
                break

        base = "personal" if offline_src == "offline_personal" else "popular"
        scenario = base + ("+online" if online else "")
        return {"user_id": user_id, "k": k, "scenario": scenario,
                "history_len": len(history), "recommendations": result[:k]}


recommender = Recommender()


@asynccontextmanager
async def lifespan(app: FastAPI):
    recommender.load(DATA_DIR)
    yield


app = FastAPI(title="Music recommendations service", lifespan=lifespan)


class Event(BaseModel):
    user_id: int
    track_id: int


@app.get("/health")
def health():
    return {"status": "ok", "personal_users": len(recommender.personal_index)}


@app.post("/events")
def add_event(event: Event):
    """Добавляет прослушанный трек в онлайн-историю пользователя."""
    n = recommender.add_event(event.user_id, event.track_id)
    return {"user_id": event.user_id, "history_len": n}


@app.get("/events/{user_id}")
def get_events(user_id: int):
    return {"user_id": user_id, "history": recommender.get_history(user_id)}


@app.delete("/events/{user_id}")
def clear_events(user_id: int):
    recommender.clear_history(user_id)
    return {"user_id": user_id, "history": []}


@app.get("/recommendations")
def get_recommendations(user_id: int = Query(..., description="Идентификатор пользователя"),
                        k: int = Query(10, ge=1, le=MAX_K, description="Сколько треков вернуть")):
    return recommender.recommend(user_id, k)


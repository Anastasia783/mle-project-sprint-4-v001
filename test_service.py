#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import sys

import pandas as pd
import pyarrow.parquet as pq
import requests

BASE = os.getenv("SERVICE_URL", "http://127.0.0.1:8000")
DATA_DIR = os.getenv("RECS_DIR", "data")
K = 10
COLD_USER = 10**9  # заведомо отсутствует в данных
failed = []


def check(cond, msg):
    print(("  OK   " if cond else "  FAIL ") + msg)
    if not cond:
        failed.append(msg)


def recs(user_id, k=K):
    r = requests.get(f"{BASE}/recommendations", params={"user_id": user_id, "k": k}, timeout=30)
    r.raise_for_status()
    return r.json()


def ids(resp):
    return [x["track_id"] for x in resp["recommendations"]]


def sources(resp):
    return [x["source"] for x in resp["recommendations"]]


def show(resp):
    print(f"  scenario={resp['scenario']} history_len={resp['history_len']}")
    for i, x in enumerate(resp["recommendations"], 1):
        print(f"    {i:2d}. track_id={x['track_id']:<10d} source={x['source']}")


def personal_users(n=2):
    """Первые n пользователей с персональными (не запасными) рекомендациями."""
    pf = pq.ParquetFile(os.path.join(DATA_DIR, "recommendations.parquet"))
    for batch in pf.iter_batches(batch_size=5000, columns=["user_id", "ranker_score"]):
        df = batch.to_pandas()
        users = df.loc[df["ranker_score"].notna(), "user_id"].unique().tolist()
        if len(users) >= n:
            return [int(u) for u in users[:n]]
    raise RuntimeError("Не нашлось пользователей с персональными рекомендациями")


def offline_expected(user_id, k):
    df = pd.read_parquet(os.path.join(DATA_DIR, "recommendations.parquet"),
                         columns=["user_id", "track_id", "rank"], filters=[("user_id", "==", int(user_id))])
    return df.sort_values("rank")["track_id"].head(k).tolist()


def popular_expected(k):
    return pd.read_parquet(os.path.join(DATA_DIR, "top_popular.parquet"), columns=["track_id"])["track_id"].head(k).tolist()


def main():
    print(f"Сервис: {BASE}")
    health = requests.get(f"{BASE}/health", timeout=10).json()
    check(health.get("status") == "ok", f"/health отвечает: {health}")

    user_a, user_b = personal_users(2)
    sim = pd.read_parquet(os.path.join(DATA_DIR, "similar.parquet"), columns=["track_id", "similar_track_id"])
    seeds = [int(t) for t in sim["track_id"].drop_duplicates().head(3)]
    similar_pool = set(sim.loc[sim["track_id"].isin(seeds), "similar_track_id"].astype(int))
    for u in (COLD_USER, user_a, user_b):
        requests.delete(f"{BASE}/events/{u}", timeout=10)

    print(f"1. Пользователь без персональных рекомендаций (user_id={COLD_USER}) ===")
    r = recs(COLD_USER)
    show(r)
    check(r["scenario"] == "popular", "сценарий popular")
    check(ids(r) == popular_expected(K), "выдан топ популярных из top_popular.parquet")
    check(len(r["recommendations"]) == K, f"выдано {K} рекомендаций")

    print(f"2. Персональные рекомендации без онлайн-истории (user_id={user_a}) ===")
    r = recs(user_a)
    show(r)
    check(r["scenario"] == "personal", "сценарий personal")
    check(ids(r) == offline_expected(user_a, K), "выданы первые K рекомендаций из recommendations.parquet")
    check(set(sources(r)) == {"offline_personal"}, "все источники offline_personal")

    print(f"\n3. Персональные рекомендации и онлайн-история (user_id={user_b}) ===")
    before = recs(user_b)
    print("  До добавления событий:")
    show(before)
    for t in seeds:
        e = requests.post(f"{BASE}/events", json={"user_id": user_b, "track_id": t}, timeout=10)
        e.raise_for_status()
    print(f"  Добавлена онлайн-история: {seeds}")
    after = recs(user_b)
    print("  После добавления событий:")
    show(after)
    check(after["scenario"] == "personal+online", "сценарий personal+online")
    check(after["history_len"] == len(seeds), "история пользователя учтена сервисом")
    check(sources(after)[0] == "online_similar", "на первой позиции онлайн-рекомендация")
    check("offline_personal" in sources(after), "в выдаче есть и офлайн-рекомендации")
    online_ids = [x["track_id"] for x in after["recommendations"] if x["source"] == "online_similar"]
    check(len(online_ids) > 0 and set(online_ids) <= similar_pool, "онлайн-треки - похожие на прослушанные")
    check(not set(seeds) & set(ids(after)), "прослушанные треки исключены из выдачи")
    check(ids(after) != ids(before), "выдача изменилась после появления истории")

    print(f"\n=== 4. Дополнительно: новый пользователь с онлайн-историей (user_id={COLD_USER}) ===")
    requests.post(f"{BASE}/events", json={"user_id": COLD_USER, "track_id": seeds[0]}, timeout=10).raise_for_status()
    r = recs(COLD_USER)
    show(r)
    check(r["scenario"] == "popular+online", "сценарий popular+online")
    requests.delete(f"{BASE}/events/{COLD_USER}", timeout=10)

    print("\n=== 5. Дополнительно: некорректный запрос (k=0) ===")
    bad = requests.get(f"{BASE}/recommendations", params={"user_id": user_a, "k": 0}, timeout=10)
    check(bad.status_code == 422, f"сервис отклоняет k=0 (код {bad.status_code})")

    for u in (user_a, user_b):
        requests.delete(f"{BASE}/events/{u}", timeout=10)

    print()
    if failed:
        print(f"ТЕСТЫ НЕ ПРОЙДЕНЫ ({len(failed)}):")
        for m in failed:
            print("  -", m)
        sys.exit(1)
    print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ")


if __name__ == "__main__":
    main()


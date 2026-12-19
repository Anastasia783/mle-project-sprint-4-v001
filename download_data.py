"""Скачивает файлы с офлайн-рекомендациями из S3 в папку data/ (или RECS_DIR)."""
import os

import boto3
from dotenv import load_dotenv

FILES = ["recommendations.parquet", "top_popular.parquet", "similar.parquet", "personal_als.parquet"]
DATA_DIR = os.getenv("RECS_DIR", "data")

for p in (".env", os.path.expanduser("~/.env")):
    if os.path.exists(p):
        load_dotenv(p)

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
)
bucket = os.environ["S3_BUCKET_NAME"]
os.makedirs(DATA_DIR, exist_ok=True)

for name in FILES:
    dst = os.path.join(DATA_DIR, name)
    if os.path.exists(dst):
        print("уже есть:", dst)
        continue
    s3.download_file(bucket, f"recsys/recommendations/{name}", dst)
    print("скачан:", dst, round(os.path.getsize(dst) / 1e6, 1), "МБ")

# scripts/03_load_to_pinecone.py
import os
import time

import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
# ssl_ca_certs потрібен лише за корпоративним проксі, інакше None (certifi)
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"],
              ssl_ca_certs=os.getenv("SSL_CERT_FILE"))

# Створюємо індекс (якщо не існує)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    print(f"Створено індекс {INDEX_NAME}")
else:
    print(f"Індекс {INDEX_NAME} вже існує")

while not pc.describe_index(INDEX_NAME).status["ready"]:
    time.sleep(1)

description = pc.describe_index(INDEX_NAME)
print(f"Розмірність: {description.dimension}, метрика: {description.metric}")
index = pc.Index(INDEX_NAME)

df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
embeddings = np.load(INPUT_EMBEDDINGS)
assert len(df) == len(embeddings), "Кількість статей і ембеддингів не збігається"

for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Завантаження в Pinecone"):
    batch = df.iloc[start:start + BATCH_SIZE]
    vectors = [
        {
            "id": f"paper_{i}",
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": row["id"],
                "title":    row["title"],
                "abstract": row["abstract"][:500],
                "authors":  row["authors"][:200],
                "year":     int(row["year"]),
                "category": row["category"],
            },
        }
        for i, row in batch.iterrows()
    ]
    index.upsert(vectors=vectors)

# Pinecone оновлює статистику з затримкою (eventual consistency)
for _ in range(60):
    total = index.describe_index_stats()["total_vector_count"]
    if total >= len(df):
        break
    time.sleep(2)

print(f"Векторів в індексі {INDEX_NAME}: {total}")

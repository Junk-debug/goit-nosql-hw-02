# scripts/04_search.py
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"],
              ssl_ca_certs=os.getenv("SSL_CERT_FILE"))
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract
abstracts = dict(zip(df["id"], df["abstract"]))


def encode_query(query: str) -> np.ndarray:
    return model.encode(query, normalize_embeddings=True, convert_to_numpy=True)


def search(query: str, metadata_filter: dict | None = None) -> None:
    print(f"\nЗапит: {query!r}")
    print(f"Фільтр: {metadata_filter}")
    matches = index.query(
        vector=encode_query(query).tolist(),
        top_k=TOP_K,
        filter=metadata_filter,
        include_metadata=True,
    )["matches"]
    if not matches:
        print("  (нічого не знайдено)")
    for rank, match in enumerate(matches, 1):
        meta = match["metadata"]
        print(f"  {rank}. [{match['score']:.4f}] {meta['title']}")
        print(f"     {meta['category']}, {int(meta['year'])}, arXiv:{meta['arxiv_id']}")
        print(f"     {abstracts[meta['arxiv_id']][:160]}...")


print("=" * 80, "\n1. Чистий семантичний пошук")
search("teaching machines to recognize objects in pictures")

print("\n" + "=" * 80, "\n2. Пошук з фільтрацією")
current_year = pd.Timestamp.now().year
corpus_last_year = int(df["year"].max())
print(f"Роки в корпусі: {int(df['year'].min())}-{corpus_last_year}")
print(f"Статей cs.LG у корпусі: {(df['category'] == 'cs.LG').sum()}")

print("\n--- Приклад A: reinforcement learning, cs.LG, останні 5 років від сьогодні")
search("reinforcement learning", {"$and": [
    {"year": {"$gte": current_year - 4}}, {"category": {"$eq": "cs.LG"}}]})

print("\n--- Приклад A': останні 5 років відносно найновішої статті корпусу")
search("reinforcement learning", {"$and": [
    {"year": {"$gte": corpus_last_year - 4}}, {"category": {"$eq": "cs.LG"}}]})

print("\n--- Приклад B: статті до 2015 року, будь-яка категорія")
search("reinforcement learning", {"year": {"$lt": 2015}})

print("\n" + "=" * 80, "\n3. Порівняння метрик на локальних ембеддингах")
embeddings = np.load("embeddings/embeddings.npy")


def top_by_metric(vectors: np.ndarray, query_vector: np.ndarray) -> dict:
    """Повертає для кожної метрики пари (індекс, значення) топ-K."""
    dot = vectors @ query_vector
    cosine = dot / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector))
    l2 = np.linalg.norm(vectors - query_vector, axis=1)
    return {
        "cosine": [(int(i), float(cosine[i])) for i in np.argsort(-cosine)[:TOP_K]],
        "dot":    [(int(i), float(dot[i])) for i in np.argsort(-dot)[:TOP_K]],
        "L2":     [(int(i), float(l2[i])) for i in np.argsort(l2)[:TOP_K]],
    }


def print_comparison(results: dict) -> None:
    for metric, top in results.items():
        print(f"\n  {metric}:")
        for rank, (i, value) in enumerate(top, 1):
            print(f"    {rank}. {value:.4f}  [{i}] {df.iloc[i]['title'][:80]}")
    ids = {metric: [i for i, _ in top] for metric, top in results.items()}
    print(f"\n  cosine == dot: {ids['cosine'] == ids['dot']}")
    print(f"  cosine == L2:  {ids['cosine'] == ids['L2']}")


query = "teaching machines to recognize objects in pictures"
print(f"Запит: {query!r}")
print_comparison(top_by_metric(embeddings, encode_query(query)))

print("\n" + "=" * 80, "\n4. Той самий експеримент БЕЗ нормалізації (перші 2000 статей)")
sample = df.head(2000)
raw = model.encode((sample["title"] + " [SEP] " + sample["abstract"]).tolist(),
                   batch_size=64, convert_to_numpy=True, show_progress_bar=False)
raw_query = model.encode(query, convert_to_numpy=True)
norms = np.linalg.norm(raw, axis=1)
print(f"Норми векторів: min {norms.min():.2f}, max {norms.max():.2f}; норма запиту {np.linalg.norm(raw_query):.2f}")
print_comparison(top_by_metric(raw, raw_query))

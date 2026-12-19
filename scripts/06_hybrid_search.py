# scripts/06_hybrid_search.py
import os
import re

import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати
SHOW = 5
RRF_K = 60

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"],
              ssl_ca_certs=os.getenv("SSL_CERT_FILE"))
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


bm25 = BM25Okapi([tokenize(f"{t} {a}") for t, a in zip(df["title"], df["abstract"])])


def bm25_search(query: str) -> list[int]:
    scores = bm25.get_scores(tokenize(query))
    order = scores.argsort()[::-1][:TOP_K]
    return [int(i) for i in order if scores[i] > 0]


def vector_search(query: str) -> list[int]:
    vector = model.encode(query, normalize_embeddings=True).tolist()
    matches = index.query(vector=vector, top_k=TOP_K)["matches"]
    return [int(m["id"].removeprefix("paper_")) for m in matches]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:TOP_K]


def hybrid_search(query: str, k: int = RRF_K) -> list[tuple[int, float]]:
    return rrf([bm25_search(query), vector_search(query)], k)


def title(i: int) -> str:
    return df.at[i, "title"][:85]


for query in ("BERT fine-tuning",
              "Yann LeCun convolutional networks",
              "making computers understand human emotions from text"):
    keyword, semantic = bm25_search(query), vector_search(query)
    print("=" * 80, f"\nЗапит: {query!r}")
    for name, results in (("BM25", keyword), ("Векторний", semantic)):
        print(f"\n  {name}:")
        for rank, i in enumerate(results[:SHOW], 1):
            print(f"    {rank}. [{i}] {title(i)}")
    for k in (RRF_K, 1):
        print(f"\n  Гібридний RRF (k={k}):")
        for rank, (i, score) in enumerate(rrf([keyword, semantic], k)[:SHOW], 1):
            places = [str(r.index(i) + 1) if i in r else "-" for r in (keyword, semantic)]
            print(f"    {rank}. {score:.4f} [{i}] {title(i)}  (BM25 #{places[0]}, вектор #{places[1]})")

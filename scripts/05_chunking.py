# scripts/05_chunking.py
import os
import re
import time

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
NUM_PAPERS = 30
CHUNK_WORDS = 60    # розмір fixed-чанка і максимум semantic-чанка
OVERLAP_WORDS = 10
BATCH_SIZE = 100
TOP_K = 5
QUERIES = [
    "dark matter and the formation of galaxies",
    "quantum entanglement and information",
    "numerical simulations compared with experimental measurements",
]

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"],
              ssl_ca_certs=os.getenv("SSL_CERT_FILE"))
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")


def fixed_size_chunks(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def split_sentences(text: str) -> list[str]:
    # Не ріжемо після типових скорочень та перед малою літерою
    pattern = r"(?<=[.!?])(?<!e\.g\.)(?<!i\.e\.)(?<!al\.)(?<!Fig\.)(?<!Eq\.)(?<!vs\.)\s+(?=[A-Z0-9$(\\])"
    return [s.strip() for s in re.split(pattern, " ".join(text.split())) if s.strip()]


def semantic_chunks(text: str, max_words: int = CHUNK_WORDS) -> list[str]:
    """Додаємо цілі речення, доки не перевищимо max_words. Довге речення лишається цілим."""
    chunks, current, length = [], [], 0
    for sentence in split_sentences(text):
        words = len(sentence.split())
        if current and length + words > max_words:
            chunks.append(" ".join(current))
            current, length = [], 0
        current.append(sentence)
        length += words
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(papers: pd.DataFrame, splitter) -> list[dict]:
    records = []
    for _, row in papers.iterrows():
        for number, text in enumerate(splitter(row["abstract"])):
            records.append({
                "id": f"{row['id']}_chunk_{number}",
                "arxiv_id": row["id"],
                "title": row["title"],
                "chunk_text": text,
                "chunk_number": number,
                "year": int(row["year"]),
                "category": row["category"],
            })
    return records


def describe(name: str, chunks: list[dict]) -> None:
    lengths = [len(c["chunk_text"].split()) for c in chunks]
    mid_start = sum(not re.match(r"[A-Z0-9$(\\\[]", c["chunk_text"]) for c in chunks)
    mid_end = sum(not c["chunk_text"].rstrip().endswith((".", "!", "?")) for c in chunks)
    print(f"{name}: {len(chunks)} чанків, слів у чанку: min {min(lengths)}, "
          f"середнє {sum(lengths) / len(lengths):.1f}, max {max(lengths)}")
    print(f"  починаються з малої літери чи розділового знака: {mid_start}; "
          f"не закінчуються кінцем речення: {mid_end}")


def get_index(name: str):
    if name not in pc.list_indexes().names():
        pc.create_index(name=name, dimension=VECTOR_DIM, metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    while not pc.describe_index(name).status["ready"]:
        time.sleep(1)
    return pc.Index(name)


def upload(index, name: str, chunks: list[dict]) -> None:
    vectors = model.encode([c["chunk_text"] for c in chunks], batch_size=64,
                           normalize_embeddings=True, show_progress_bar=False)
    for start in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"Завантаження {name}"):
        index.upsert(vectors=[
            {"id": c["id"], "values": v.tolist(),
             "metadata": {k: val for k, val in c.items() if k != "id"}}
            for c, v in zip(chunks[start:start + BATCH_SIZE], vectors[start:start + BATCH_SIZE])
        ])
    for _ in range(60):
        total = index.describe_index_stats()["total_vector_count"]
        if total >= len(chunks):
            break
        time.sleep(2)
    print(f"Векторів в індексі {name}: {total}")


def search_chunks(index, query: str) -> None:
    vector = model.encode(query, normalize_embeddings=True).tolist()
    matches = index.query(vector=vector, top_k=TOP_K, include_metadata=True)["matches"]
    for rank, match in enumerate(matches, 1):
        meta = match["metadata"]
        print(f"  {rank}. [{match['score']:.4f}] {meta['title'][:80]} (чанк {int(meta['chunk_number'])})")
        print(f"     {meta['chunk_text'][:160]}...")


longest = df.loc[df["abstract"].str.split().str.len().sort_values(ascending=False, kind="stable").index[:NUM_PAPERS]]
word_counts = longest["abstract"].str.split().str.len()
print(f"Обрано {len(longest)} статей з найдовшими анотаціями: {word_counts.min()}-{word_counts.max()} слів")
print("Категорії:", longest["category"].value_counts().to_dict())

chunk_sets = {
    "arxiv-chunks-fixed": build_chunks(longest, fixed_size_chunks),
    "arxiv-chunks-semantic": build_chunks(longest, semantic_chunks),
}
for name, chunks in chunk_sets.items():
    describe(name, chunks)

print("\nВплив overlap (fixed-size, чанк 60 слів):")
total_words = int(word_counts.sum())
for overlap in (0, 10, 20, 30):
    chunks = build_chunks(longest, lambda t: fixed_size_chunks(t, overlap=overlap))
    stored = sum(len(c["chunk_text"].split()) for c in chunks)
    print(f"  overlap={overlap:>2}: {len(chunks)} чанків, збережено {stored} слів "
          f"({stored / total_words:.0%} від {total_words} слів оригіналу)")

example = longest.iloc[0]
print(f"\nПриклад: {example['title']}")
for name, splitter in (("fixed", fixed_size_chunks), ("semantic", semantic_chunks)):
    first, second = splitter(example["abstract"])[:2]
    print(f"  {name}: кінець чанка 0: ...{first[-90:]!r}")
    print(f"  {name}: початок чанка 1: {second[:90]!r}...")

indexes = {}
for name, chunks in chunk_sets.items():
    print()
    indexes[name] = get_index(name)
    upload(indexes[name], name, chunks)

for query in QUERIES:
    for name, index in indexes.items():
        print(f"\nЗапит: {query!r} -> {name}")
        search_chunks(index, query)

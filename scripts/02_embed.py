# scripts/02_embed.py
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_FILE   = "embeddings/embeddings.npy"
MODEL_NAME    = "allenai/specter2_base"
BATCH_SIZE    = 64

df = pd.read_parquet(INPUT_PARQUET)

# Формат входу, на якому навчена модель: title [SEP] abstract
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

model = SentenceTransformer(MODEL_NAME)
embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

token_lengths = [len(ids) for ids in model.tokenizer(texts)["input_ids"]]
too_long = sum(n > model.max_seq_length for n in token_lengths)

print(f"Оброблено текстів: {len(texts)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")
print(f"Довжина в токенах: медіана {int(np.median(token_lengths))}, максимум {max(token_lengths)}")
print(f"Текстів довших за {model.max_seq_length} токенів (обрізаються): {too_long}")

os.makedirs("embeddings", exist_ok=True)
np.save(OUTPUT_FILE, embeddings)
print(f"Збережено в {OUTPUT_FILE}, форма {embeddings.shape}")

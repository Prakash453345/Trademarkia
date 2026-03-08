"""
ingest.py — One-Time Data Ingestion Script

Orchestrates the full ingestion pipeline:
  1. Load and clean the 20 Newsgroups dataset
  2. Embed all documents using all-MiniLM-L6-v2
  3. Ingest embeddings + metadata into persistent ChromaDB

Run once before starting the API server:
    python scripts/ingest.py
"""

import sys
import os
import time

# Ensure the project root is on the Python path so we can import src.*
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import load_and_clean_dataset
from src.embedder import SemanticEmbedder
from src.vector_store import VectorStore


def main():
    print("=" * 60)
    print("  20 Newsgroups — Ingestion Pipeline")
    print("=" * 60)

    # ── Step 1: Load & clean ─────────────────────────────────────
    df = load_and_clean_dataset(subset="all")

    # ── Step 2: Embed ────────────────────────────────────────────
    embedder = SemanticEmbedder()

    print(f"\n[ingest] Embedding {len(df):,} documents …")
    t0 = time.time()
    embeddings = embedder.embed_batch(df["cleaned_text"].tolist(), batch_size=64)
    embed_time = time.time() - t0
    print(f"[ingest] Embedding complete in {embed_time:.1f}s")

    # ── Step 3: Store in ChromaDB ────────────────────────────────
    store = VectorStore()
    total = store.ingest(df, embeddings)

    # ── Summary ──────────────────────────────────────────────────
    db_path = os.path.abspath("./embeddings/chroma_db")
    db_size = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, filenames in os.walk(db_path)
        for f in filenames
    ) if os.path.exists(db_path) else 0

    print("\n" + "=" * 60)
    print("  Ingestion Summary")
    print("=" * 60)
    print(f"  Documents ingested : {total:,}")
    print(f"  Embedding time     : {embed_time:.1f}s")
    print(f"  Embedding dimension: {embeddings.shape[1]}")
    print(f"  Storage size       : {db_size / 1024 / 1024:.1f} MB")
    print(f"  Storage path       : {db_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

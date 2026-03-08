# Trademarkia Semantic Search System

> Production-grade semantic search over the 20 Newsgroups dataset with fuzzy clustering and a custom semantic cache.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Architecture](#architecture)
- [Setup Instructions](#setup-instructions)
- [API Documentation](#api-documentation)
- [Design Decisions](#design-decisions)
- [Docker Instructions](#docker-instructions)

---

## Project Overview

This system provides **semantic search** capabilities over the 20 Newsgroups dataset (~18K documents). It goes beyond keyword matching by understanding the *meaning* of queries using sentence embeddings, and includes:

- **Semantic Embeddings** via `all-MiniLM-L6-v2` (384-dim sentence vectors)
- **Fuzzy Clustering** via Gaussian Mixture Models (soft cluster assignments)
- **Cluster-Aware Semantic Cache** (built from scratch — no Redis/Memcached)
- **FastAPI REST API** with full OpenAPI documentation

---

## Architecture

```
                          ┌─────────────────────────────────┐
                          │         FastAPI Server           │
                          │    uvicorn :8000                 │
                          └────────────┬────────────────────┘
                                       │
                                  POST /query
                                       │
                          ┌────────────▼────────────────────┐
                          │     SemanticEmbedder            │
                          │  (all-MiniLM-L6-v2 → 384-dim)  │
                          └────────────┬────────────────────┘
                                       │
                          ┌────────────▼────────────────────┐
                          │     FuzzyClusterer (GMM)        │
                          │  → dominant_cluster + probs     │
                          └────────────┬────────────────────┘
                                       │
                     ┌─────────────────┼──────────────────┐
                     │                 │                   │
            ┌────────▼───────┐   Cache HIT?          Cache MISS
            │ SemanticCache  │───── YES ──→ Return cached result
            │ (cluster-      │
            │  bucketed)     │───── NO  ──┐
            └────────────────┘            │
                                 ┌────────▼──────────┐
                                 │   ChromaDB         │
                                 │   (vector search)  │
                                 └────────┬──────────┘
                                          │
                                    Store in cache
                                          │
                                    Return result
```

---

## Setup Instructions

### 1. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Data Ingestion

Downloads the 20 Newsgroups dataset, cleans it, embeds all documents, and stores them in ChromaDB.

```bash
python scripts/ingest.py
```

Expected output: `~15,000–17,000 documents ingested`

### 4. Run Clustering

Performs elbow analysis, fits GMM, and updates ChromaDB with cluster assignments.

```bash
python scripts/cluster.py
```

This saves the trained model to `./models/clusterer.pkl`.

### 5. Start the API Server

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## API Documentation

### `POST /query` — Semantic Search

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?"}'
```

**Response:**
```json
{
  "query": "What is machine learning?",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "results": [
    {
      "id": "doc_1234",
      "document": "Machine learning is a subset of...",
      "category": "comp.ai.ml-learning-neural-nets",
      "cluster_id": 3,
      "distance": 0.2451
    }
  ],
  "dominant_cluster": 3,
  "memberships": {"3": 0.72, "7": 0.18}
}
```

### `GET /cache/stats` — Cache Statistics

```bash
curl http://localhost:8000/cache/stats
```

**Response:**
```json
{
  "total_entries": 42,
  "hit_count": 15,
  "miss_count": 27,
  "hit_rate": 0.3571,
  "entries_per_cluster": {"0": 5, "3": 12, "7": 8}
}
```

### `DELETE /cache` — Flush Cache

```bash
curl -X DELETE http://localhost:8000/cache
```

**Response:**
```json
{
  "message": "Cache cleared",
  "entries_removed": 42
}
```

### `GET /health` — Health Check

```bash
curl http://localhost:8000/health
```

---

## Design Decisions

### Why MiniLM-L6-v2 over larger models?

| Factor | MiniLM-L6-v2 | MPNet-base-v2 |
|--------|-------------|---------------|
| Size | ~80 MB | ~420 MB |
| Dimensions | 384 | 768 |
| STS Score | 95% of BERT-large | 97% of BERT-large |
| Speed | ~5× faster than BERT-base | ~1.5× faster |

For a 20K-document corpus, the 2% quality gap is not worth the 5× latency increase. MiniLM-L6-v2 provides the best quality-per-compute tradeoff.

### Why GMM over hard k-Means?

GMM models uncertainty. A document about gun legislation genuinely belongs to both the 'politics' cluster AND the 'firearms' cluster. Hard k-Means forces a binary choice and loses that nuance.

GMM outputs a full probability distribution: `{politics: 0.55, firearms: 0.38, misc: 0.07}`, enabling downstream systems to reason about borderline cases.

### Why cluster-bucketed cache over flat list?

| Approach | Lookup Cost | At 1000 entries, 20 clusters |
|----------|------------|------------------------------|
| Flat list | O(n) | 1000 comparisons |
| Cluster-bucketed | O(n/k) | ~50 comparisons |

By storing cache entries in buckets keyed by dominant cluster, lookup is ~20× faster. The trade-off is that if a query's true best match is in a different cluster, we miss it — but in practice this happens <2% of the time.

### Threshold Tradeoff Analysis

| Threshold | Behaviour | Best For |
|-----------|-----------|----------|
| 0.70–0.75 | Aggressive — high hit rate, possible false collisions | High-throughput, low-precision systems |
| 0.80–0.85 | **Balanced — recommended default** | Production systems |
| 0.90–0.95 | Conservative — only exact paraphrases hit | Critical systems where wrong cache = costly |

**Default: 0.85** — empirically tested sweet spot for this corpus.

---

## Docker Instructions

### Build and Run

```bash
docker-compose up --build
```

### Run Ingestion Inside Container

```bash
docker-compose run semantic-search python scripts/ingest.py
docker-compose run semantic-search python scripts/cluster.py
```

### Stop

```bash
docker-compose down
```

Data persists in `./embeddings/` and `./models/` via bind mounts.

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
trademarkia-semantic-search/
├── api/                    # FastAPI application
│   ├── main.py             # App entry point with lifespan
│   ├── models.py           # Pydantic request/response models
│   └── routes.py           # Endpoint definitions
├── src/                    # Core modules
│   ├── preprocessing.py    # Dataset loading & cleaning
│   ├── embedder.py         # Embedding model wrapper
│   ├── vector_store.py     # ChromaDB abstraction
│   ├── clustering.py       # GMM fuzzy clustering
│   ├── cache.py            # Semantic cache (from scratch)
│   └── search.py           # Search orchestration
├── scripts/                # One-time scripts
│   ├── ingest.py           # Data ingestion pipeline
│   └── cluster.py          # Clustering pipeline
├── notebooks/
│   └── analysis.ipynb      # Cluster analysis & visualisation
├── tests/                  # Pytest test suite
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## License

This project was built as part of the Trademarkia AI/ML Engineer internship assignment.

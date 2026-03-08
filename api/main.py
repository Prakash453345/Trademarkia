"""
main.py — FastAPI Application Entry Point

Uses the lifespan context manager pattern (recommended over deprecated
@app.on_event) to initialise and tear down shared resources:
  • SemanticEmbedder  — loads the sentence-transformer model
  • FuzzyClusterer    — loads the pre-trained GMM from disk
  • VectorStore       — opens the persistent ChromaDB collection
  • SemanticCache     — initialises in-memory cache
  • SearchEngine      — wires everything together

Start with:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from api.models import HealthResponse
from api.routes import router
from src.embedder import SemanticEmbedder
from src.clustering import FuzzyClusterer
from src.vector_store import VectorStore
from src.cache import SemanticCache
from src.search import SearchEngine

# Load environment variables from .env (if present)
load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: load models and initialise services.
    Shutdown: clean up resources.
    """
    print("=" * 60)
    print("  Semantic Search API — Starting Up")
    print("=" * 60)

    # ── Configuration ────────────────────────────────────────────
    similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.85"))
    chroma_db_path = os.getenv("CHROMA_DB_PATH", "./embeddings/chroma_db")
    model_path = os.getenv("CLUSTERER_MODEL_PATH", "./models/clusterer.pkl")
    n_results = int(os.getenv("TOP_K_RESULTS", "10"))

    # ── Load components ──────────────────────────────────────────
    embedder = SemanticEmbedder()
    clusterer = FuzzyClusterer()
    clusterer.load(model_path)
    vector_store = VectorStore(persist_dir=chroma_db_path)
    cache = SemanticCache(similarity_threshold=similarity_threshold)

    # ── Wire up search engine ────────────────────────────────────
    engine = SearchEngine(
        embedder=embedder,
        clusterer=clusterer,
        vector_store=vector_store,
        cache=cache,
        n_results=n_results,
    )

    # Attach to app.state so route handlers can access them
    app.state.embedder = embedder
    app.state.clusterer = clusterer
    app.state.vector_store = vector_store
    app.state.cache = cache
    app.state.search_engine = engine

    print("=" * 60)
    print("  ✓ All components loaded — API is ready")
    print("=" * 60)

    yield  # ← application runs here

    # ── Shutdown ─────────────────────────────────────────────────
    print("[api] Shutting down …")


# ──────────────────────────────────────────────────────────────────────
# FastAPI app
# ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Trademarkia Semantic Search API",
    description=(
        "Production-grade semantic search over the 20 Newsgroups dataset "
        "with fuzzy clustering and a custom semantic cache."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins for development / demo purposes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include endpoint routes
app.include_router(router)


# ──────────────────────────────────────────────────────────────────────
# Health check
# ──────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Quick liveness probe with system stats."""
    return HealthResponse(
        status="ok",
        cache_entries=sum(len(v) for v in app.state.cache.cache.values()),
        vector_store_documents=app.state.vector_store.count(),
    )

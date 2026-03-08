"""
models.py — Pydantic Request / Response Models

Defines the data contracts for the FastAPI endpoints.  Using Pydantic
models ensures automatic validation, serialisation, and OpenAPI schema
generation.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ──────────────────────────────────────────────────────────────────────
# Request models
# ──────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Incoming search query from the client."""
    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Natural language search query",
        examples=["What is machine learning?"],
    )


# ──────────────────────────────────────────────────────────────────────
# Response models
# ──────────────────────────────────────────────────────────────────────

class SearchResult(BaseModel):
    """A single document returned from the vector store."""
    id: str
    document: str
    category: str
    cluster_id: int
    distance: float


class QueryResponse(BaseModel):
    """Full response for a /query request."""
    query: str
    cache_hit: bool
    matched_query: Optional[str] = None
    similarity_score: Optional[float] = None
    results: list[SearchResult]
    dominant_cluster: int
    memberships: dict


class CacheStats(BaseModel):
    """Response for GET /cache/stats."""
    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float
    entries_per_cluster: dict


class CacheFlushResponse(BaseModel):
    """Response for DELETE /cache."""
    message: str
    entries_removed: int


class HealthResponse(BaseModel):
    """Response for GET /health."""
    status: str
    cache_entries: int
    vector_store_documents: int

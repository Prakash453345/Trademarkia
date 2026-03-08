"""
routes.py — FastAPI Endpoint Definitions

Three main endpoints:
  POST   /query        — Semantic search with caching
  GET    /cache/stats  — Cache performance statistics
  DELETE /cache        — Flush all cache entries
"""

from fastapi import APIRouter, Request

from api.models import (
    QueryRequest,
    QueryResponse,
    SearchResult,
    CacheStats,
    CacheFlushResponse,
)

router = APIRouter()


# ──────────────────────────────────────────────────────────────────────
# POST /query — Main search endpoint
# ──────────────────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse)
async def semantic_search(body: QueryRequest, request: Request):
    """
    Execute a semantic search query with cache awareness.

    Flow:
      1. Embed the incoming query
      2. Determine dominant cluster via GMM
      3. Check semantic cache for a similar prior query
      4. On HIT  → return cached result (fast path)
      5. On MISS → query ChromaDB → store result in cache → return
    """
    engine = request.app.state.search_engine
    raw_result = engine.search(body.query)

    # Convert raw dict results to Pydantic models
    results = [
        SearchResult(
            id=r["id"],
            document=r["document"],
            category=r["category"],
            cluster_id=r.get("cluster_id", -1),
            distance=r.get("distance", 0.0),
        )
        for r in raw_result["results"]
    ]

    return QueryResponse(
        query=raw_result["query"],
        cache_hit=raw_result["cache_hit"],
        matched_query=raw_result["matched_query"],
        similarity_score=raw_result["similarity_score"],
        results=results,
        dominant_cluster=raw_result["dominant_cluster"],
        memberships=raw_result["memberships"],
    )


# ──────────────────────────────────────────────────────────────────────
# GET /cache/stats — Cache statistics
# ──────────────────────────────────────────────────────────────────────

@router.get("/cache/stats", response_model=CacheStats)
async def cache_stats(request: Request):
    """Return current cache performance statistics."""
    cache = request.app.state.cache
    stats = cache.get_stats()
    return CacheStats(**stats)


# ──────────────────────────────────────────────────────────────────────
# DELETE /cache — Flush cache
# ──────────────────────────────────────────────────────────────────────

@router.delete("/cache", response_model=CacheFlushResponse)
async def flush_cache(request: Request):
    """Clear all cached entries and reset statistics."""
    cache = request.app.state.cache
    removed = cache.flush()
    return CacheFlushResponse(
        message="Cache cleared",
        entries_removed=removed,
    )

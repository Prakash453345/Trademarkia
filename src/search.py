"""
search.py — Core Search Logic

Orchestrates the full search pipeline:
  1. Embed the query
  2. Determine cluster memberships
  3. Check the semantic cache
  4. On cache miss: query ChromaDB and store result in cache

This module is the "glue" between the embedder, clusterer, vector store,
and cache.  It is called by the API route handler.
"""

from typing import Optional

import numpy as np

from src.embedder import SemanticEmbedder
from src.clustering import FuzzyClusterer
from src.vector_store import VectorStore
from src.cache import SemanticCache


class SearchEngine:
    """
    End-to-end semantic search engine with fuzzy cluster-aware caching.

    Cache hit path (fast):
      Query → embed → get cluster → cache lookup → cached result

    Cache miss path:
      Query → embed → get cluster → ChromaDB query → format result
                                   → cache store → return result
    """

    def __init__(
        self,
        embedder: SemanticEmbedder,
        clusterer: FuzzyClusterer,
        vector_store: VectorStore,
        cache: SemanticCache,
        n_results: int = 10,
    ):
        self.embedder = embedder
        self.clusterer = clusterer
        self.vector_store = vector_store
        self.cache = cache
        self.n_results = n_results

    def search(self, query: str) -> dict:
        """
        Execute a semantic search with cache awareness.

        Returns
        -------
        dict with keys:
          - query           : the original query string
          - cache_hit       : bool
          - matched_query   : the cached query that matched (if hit)
          - similarity_score: cosine similarity with matched query (if hit)
          - results         : list of result dicts from ChromaDB
          - dominant_cluster: the query's dominant cluster
          - memberships     : full fuzzy membership distribution
        """
        # ── Step 1: Embed the query ──────────────────────────────
        query_embedding = self.embedder.embed_single(query)

        # ── Step 2: Get cluster memberships ──────────────────────
        dominant_cluster = self.clusterer.get_dominant_cluster(query_embedding)
        memberships = self.clusterer.get_memberships(query_embedding)

        # ── Step 3: Check cache ──────────────────────────────────
        cached_entry, similarity = self.cache.lookup(
            query=query,
            query_embedding=query_embedding,
            dominant_cluster=dominant_cluster,
        )

        if cached_entry is not None:
            # Cache HIT — return stored result without touching ChromaDB
            return {
                "query": query,
                "cache_hit": True,
                "matched_query": cached_entry.query,
                "similarity_score": round(similarity, 4),
                "results": cached_entry.result,
                "dominant_cluster": dominant_cluster,
                "memberships": memberships,
            }

        # ── Step 4: Cache MISS — query ChromaDB ─────────────────
        # First try with cluster filter for relevance
        results = self.vector_store.query(
            embedding=query_embedding,
            n_results=self.n_results,
            filter_by_cluster=dominant_cluster,
        )

        # If cluster-filtered search returns too few results, fall back
        # to a global search.  This handles edge cases where a cluster
        # has very few documents.
        if len(results) < self.n_results:
            results = self.vector_store.query(
                embedding=query_embedding,
                n_results=self.n_results,
                filter_by_cluster=None,  # global search
            )

        # ── Step 5: Store in cache ───────────────────────────────
        self.cache.store(
            query=query,
            query_embedding=query_embedding,
            result=results,
            dominant_cluster=dominant_cluster,
            memberships=memberships,
        )

        return {
            "query": query,
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "results": results,
            "dominant_cluster": dominant_cluster,
            "memberships": memberships,
        }

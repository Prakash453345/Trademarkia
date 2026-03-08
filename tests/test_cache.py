"""
test_cache.py — Unit Tests for the Semantic Cache

Tests the core caching behaviour:
  - Cache miss on empty cache
  - Store and then retrieve (hit)
  - Threshold enforcement (near-miss)
  - Cluster bucketing isolation
  - Flush behaviour
  - Statistics tracking
"""

import numpy as np
import pytest

from src.cache import SemanticCache, CacheEntry, cosine_similarity


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _random_embedding(dim: int = 384, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    vec = rng.randn(dim).astype(np.float32)
    return vec / np.linalg.norm(vec)  # normalise


def _similar_embedding(base: np.ndarray, noise_scale: float = 0.05, seed: int = 1) -> np.ndarray:
    """Create an embedding similar to `base` by adding small noise."""
    rng = np.random.RandomState(seed)
    noisy = base + rng.randn(*base.shape) * noise_scale
    return noisy / np.linalg.norm(noisy)


# ──────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────

class TestCosineSmilarity:
    def test_identical_vectors(self):
        v = _random_embedding(seed=42)
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        assert abs(cosine_similarity(v1, v2)) < 1e-6

    def test_zero_vector(self):
        v1 = np.array([1.0, 2.0, 3.0])
        v2 = np.zeros(3)
        assert cosine_similarity(v1, v2) == 0.0


class TestSemanticCacheMiss:
    def test_miss_on_empty_cache(self):
        cache = SemanticCache(similarity_threshold=0.85)
        emb = _random_embedding()
        entry, sim = cache.lookup("test query", emb, dominant_cluster=0)
        assert entry is None
        assert sim is None
        assert cache.stats["misses"] == 1

    def test_miss_when_below_threshold(self):
        cache = SemanticCache(similarity_threshold=0.99)  # very strict
        base_emb = _random_embedding(seed=10)
        cache.store("original query", base_emb, [{"doc": "result"}], 0, {0: 1.0})

        # Create a somewhat different embedding
        diff_emb = _similar_embedding(base_emb, noise_scale=0.5, seed=99)
        entry, sim = cache.lookup("different query", diff_emb, dominant_cluster=0)
        assert entry is None


class TestSemanticCacheHit:
    def test_hit_with_similar_query(self):
        cache = SemanticCache(similarity_threshold=0.85)
        base_emb = _random_embedding(seed=20)
        cache.store("What is machine learning?", base_emb,
                     [{"doc": "ML result"}], 0, {0: 0.9})

        similar_emb = _similar_embedding(base_emb, noise_scale=0.02, seed=21)
        entry, sim = cache.lookup("Explain machine learning", similar_emb, dominant_cluster=0)
        assert entry is not None
        assert sim >= 0.85
        assert entry.query == "What is machine learning?"
        assert cache.stats["hits"] == 1


class TestClusterBucketing:
    def test_different_clusters_isolated(self):
        """Entries in cluster 0 should not be found when searching cluster 1."""
        cache = SemanticCache(similarity_threshold=0.85)
        emb = _random_embedding(seed=30)
        cache.store("sports query", emb, [{"doc": "sports"}], 0, {0: 0.8})

        # Same embedding, but search in a different cluster
        entry, sim = cache.lookup("sports query", emb, dominant_cluster=1)
        assert entry is None  # miss because we're in the wrong bucket

    def test_same_cluster_found(self):
        cache = SemanticCache(similarity_threshold=0.85)
        emb = _random_embedding(seed=31)
        cache.store("tech query", emb, [{"doc": "tech"}], 5, {5: 0.9})

        entry, sim = cache.lookup("tech query", emb, dominant_cluster=5)
        assert entry is not None


class TestCacheFlush:
    def test_flush_clears_all(self):
        cache = SemanticCache()
        for i in range(5):
            emb = _random_embedding(seed=40 + i)
            cache.store(f"query_{i}", emb, [{"doc": f"result_{i}"}], i % 3, {})

        removed = cache.flush()
        assert removed == 5
        assert cache.get_stats()["total_entries"] == 0
        assert cache.stats["hits"] == 0
        assert cache.stats["misses"] == 0


class TestCacheStats:
    def test_stats_tracking(self):
        cache = SemanticCache(similarity_threshold=0.85)
        emb1 = _random_embedding(seed=50)
        cache.store("query_a", emb1, [{"doc": "a"}], 0, {0: 1.0})

        # Miss
        emb2 = _random_embedding(seed=51)
        cache.lookup("query_b", emb2, dominant_cluster=0)

        # Hit
        cache.lookup("query_a_again", emb1, dominant_cluster=0)

        stats = cache.get_stats()
        assert stats["total_entries"] == 1
        assert stats["hit_count"] == 1
        assert stats["miss_count"] == 1
        assert stats["hit_rate"] == 0.5

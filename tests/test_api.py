"""
test_api.py — Integration Tests for the FastAPI Endpoints

Tests the three main API endpoints using FastAPI's TestClient.
Uses mock/stub objects to avoid loading the full ML models during tests.
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from api.main import app
from src.cache import SemanticCache


@pytest.fixture
def mock_app():
    """Set up the FastAPI app with mocked components for testing."""
    # Mock embedder
    mock_embedder = MagicMock()
    mock_embedder.embed_single.return_value = np.random.randn(384).astype(np.float32)

    # Mock clusterer
    mock_clusterer = MagicMock()
    mock_clusterer.get_dominant_cluster.return_value = 0
    mock_clusterer.get_memberships.return_value = {0: 0.85, 1: 0.10, 2: 0.05}

    # Mock vector store
    mock_vector_store = MagicMock()
    mock_vector_store.query.return_value = [
        {
            "id": "doc_1",
            "document": "Sample document about machine learning",
            "category": "comp.ai.ml",
            "cluster_id": 0,
            "distance": 0.15,
        }
    ]
    mock_vector_store.count.return_value = 100

    # Real cache (lightweight, no external deps)
    cache = SemanticCache(similarity_threshold=0.85)

    # Mock search engine
    mock_engine = MagicMock()
    mock_engine.search.return_value = {
        "query": "test query",
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "results": [
            {
                "id": "doc_1",
                "document": "Sample document about machine learning",
                "category": "comp.ai.ml",
                "cluster_id": 0,
                "distance": 0.15,
            }
        ],
        "dominant_cluster": 0,
        "memberships": {0: 0.85, 1: 0.10},
    }

    # Attach mocks to app state
    app.state.embedder = mock_embedder
    app.state.clusterer = mock_clusterer
    app.state.vector_store = mock_vector_store
    app.state.cache = cache
    app.state.search_engine = mock_engine

    return TestClient(app, raise_server_exceptions=True)


class TestQueryEndpoint:
    def test_query_returns_results(self, mock_app):
        response = mock_app.post("/query", json={"query": "What is machine learning?"})
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == "test query"
        assert isinstance(data["results"], list)
        assert len(data["results"]) > 0
        assert "cache_hit" in data
        assert "dominant_cluster" in data

    def test_query_empty_string_rejected(self, mock_app):
        response = mock_app.post("/query", json={"query": ""})
        assert response.status_code == 422  # validation error

    def test_query_missing_field_rejected(self, mock_app):
        response = mock_app.post("/query", json={})
        assert response.status_code == 422


class TestCacheStatsEndpoint:
    def test_cache_stats_returns_structure(self, mock_app):
        response = mock_app.get("/cache/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_entries" in data
        assert "hit_count" in data
        assert "miss_count" in data
        assert "hit_rate" in data


class TestCacheFlushEndpoint:
    def test_flush_clears_cache(self, mock_app):
        response = mock_app.delete("/cache")
        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "Cache cleared"
        assert "entries_removed" in data


class TestHealthEndpoint:
    def test_health_check(self, mock_app):
        response = mock_app.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "cache_entries" in data
        assert "vector_store_documents" in data

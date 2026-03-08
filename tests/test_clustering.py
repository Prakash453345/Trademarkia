"""
test_clustering.py — Unit Tests for the Fuzzy Clustering Module

Tests the FuzzyClusterer class:
  - Fitting on synthetic data
  - Membership probabilities sum to ~1
  - Dominant cluster selection
  - Save/load round-trip
"""

import os
import tempfile

import numpy as np
import pytest

from src.clustering import FuzzyClusterer


@pytest.fixture
def synthetic_embeddings():
    """Generate synthetic embedding data with 3 clear clusters."""
    rng = np.random.RandomState(42)
    n_per_cluster = 100
    dim = 50

    cluster_0 = rng.randn(n_per_cluster, dim) + np.array([5] * dim)
    cluster_1 = rng.randn(n_per_cluster, dim) + np.array([-5] * dim)
    cluster_2 = rng.randn(n_per_cluster, dim) + np.array([0] * dim)

    return np.vstack([cluster_0, cluster_1, cluster_2])


class TestFuzzyClustererFit:
    def test_fit_completes(self, synthetic_embeddings):
        clusterer = FuzzyClusterer(n_clusters=3, pca_dims=10)
        clusterer.fit(synthetic_embeddings)
        assert clusterer.gmm is not None
        assert clusterer.pca is not None

    def test_memberships_sum_to_one(self, synthetic_embeddings):
        clusterer = FuzzyClusterer(n_clusters=3, pca_dims=10)
        clusterer.fit(synthetic_embeddings)

        sample = synthetic_embeddings[0]
        memberships = clusterer.get_memberships(sample, min_probability=0.0)
        total = sum(memberships.values())
        assert abs(total - 1.0) < 0.01, f"Memberships should sum to ~1.0, got {total}"

    def test_dominant_cluster_valid(self, synthetic_embeddings):
        clusterer = FuzzyClusterer(n_clusters=3, pca_dims=10)
        clusterer.fit(synthetic_embeddings)

        for i in range(10):
            dominant = clusterer.get_dominant_cluster(synthetic_embeddings[i])
            assert 0 <= dominant < 3


class TestFuzzyClustererBatch:
    def test_batch_memberships(self, synthetic_embeddings):
        clusterer = FuzzyClusterer(n_clusters=3, pca_dims=10)
        clusterer.fit(synthetic_embeddings)

        batch = synthetic_embeddings[:5]
        memberships = clusterer.get_memberships_batch(batch, min_probability=0.0)
        assert len(memberships) == 5
        for m in memberships:
            assert abs(sum(m.values()) - 1.0) < 0.01

    def test_dominant_clusters_batch(self, synthetic_embeddings):
        clusterer = FuzzyClusterer(n_clusters=3, pca_dims=10)
        clusterer.fit(synthetic_embeddings)

        dominants = clusterer.get_dominant_clusters_batch(synthetic_embeddings)
        assert len(dominants) == len(synthetic_embeddings)
        assert all(0 <= d < 3 for d in dominants)


class TestFuzzyClustererPersistence:
    def test_save_and_load(self, synthetic_embeddings):
        clusterer = FuzzyClusterer(n_clusters=3, pca_dims=10)
        clusterer.fit(synthetic_embeddings)

        # Get memberships before save
        sample = synthetic_embeddings[0]
        original_memberships = clusterer.get_memberships(sample, min_probability=0.0)

        # Save and reload
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_model.pkl")
            clusterer.save(path)

            new_clusterer = FuzzyClusterer()
            new_clusterer.load(path)

            loaded_memberships = new_clusterer.get_memberships(sample, min_probability=0.0)

        # Check that loaded model produces same results
        for k in original_memberships:
            assert abs(original_memberships[k] - loaded_memberships[k]) < 1e-4

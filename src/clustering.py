"""
clustering.py — Fuzzy Clustering via Gaussian Mixture Models

Implements soft (fuzzy) document clustering using GMM, which naturally
outputs probability distributions over clusters rather than hard
assignments.

──────────────────────────────────────────────────────────────────────────
Why GMM over hard k-Means?

  Hard k-Means assigns each document to exactly one cluster.  But many
  real documents are genuinely multi-topic.  For example, a post about
  "gun legislation" semantically belongs to BOTH the 'politics' cluster
  AND the 'firearms' cluster.  Hard assignment forces a binary choice
  and loses that nuance.

  GMM models each cluster as a Gaussian distribution and produces a
  full posterior probability for each document — e.g.
    {politics: 0.55, firearms: 0.38, misc: 0.07}
  This lets downstream systems (like the semantic cache) reason about
  borderline cases instead of silently misclassifying them.
──────────────────────────────────────────────────────────────────────────
"""

import json
import os
import pickle
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


# ──────────────────────────────────────────────────────────────────────
# Cluster count selection
# ──────────────────────────────────────────────────────────────────────

def find_optimal_clusters(
    embeddings: np.ndarray,
    k_range: range = range(10, 35, 2),
    pca_dims: int = 50,
    random_state: int = 42,
) -> dict:
    """
    Evaluate multiple cluster counts using BIC and silhouette scores.

    GMM's Bayesian Information Criterion (BIC) penalises model complexity,
    so the *lowest* BIC indicates the best balance between fit and
    parsimony.  Silhouette score measures how well-separated the clusters
    are (higher is better).

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (n_docs, dim).  Will be PCA-reduced before fitting.
    k_range : range
        Candidate cluster counts to test.
    pca_dims : int
        Target dimensionality for PCA.  Reduces GMM fitting time from
        O(d³) to O(50³) without meaningful information loss.
    random_state : int
        For reproducibility.

    Returns
    -------
    dict
        {"k_values": [...], "bic_scores": [...], "silhouette_scores": [...],
         "optimal_k": int}
    """
    print(f"[clustering] Reducing {embeddings.shape[1]}D → {pca_dims}D via PCA …")
    pca = PCA(n_components=pca_dims, random_state=random_state)
    reduced = pca.fit_transform(embeddings)

    results = {"k_values": [], "bic_scores": [], "silhouette_scores": []}

    for k in k_range:
        print(f"  fitting GMM with k={k} …", end=" ")
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=random_state,
            max_iter=200,
            n_init=3,
        )
        gmm.fit(reduced)

        bic = gmm.bic(reduced)
        labels = gmm.predict(reduced)
        sil = silhouette_score(reduced, labels, sample_size=5000, random_state=random_state)

        results["k_values"].append(k)
        results["bic_scores"].append(bic)
        results["silhouette_scores"].append(sil)
        print(f"BIC={bic:.0f}  silhouette={sil:.4f}")

    # Optimal k: the one with the lowest BIC
    best_idx = int(np.argmin(results["bic_scores"]))
    results["optimal_k"] = results["k_values"][best_idx]
    print(f"\n[clustering] Optimal k = {results['optimal_k']} "
          f"(BIC={results['bic_scores'][best_idx]:.0f}, "
          f"silhouette={results['silhouette_scores'][best_idx]:.4f})")
    return results


# ──────────────────────────────────────────────────────────────────────
# Main clustering class
# ──────────────────────────────────────────────────────────────────────

class FuzzyClusterer:
    """
    GMM-based fuzzy clusterer that produces soft membership distributions.

    Workflow:
      1. fit()   — train GMM on the full embedding corpus
      2. get_memberships()  — get {cluster_id: probability} for a new doc
      3. save() / load()    — persist the trained model to/from disk
    """

    def __init__(self, n_clusters: int = 20, pca_dims: int = 50, random_state: int = 42):
        self.n_clusters = n_clusters
        self.pca_dims = pca_dims
        self.random_state = random_state
        self.pca: Optional[PCA] = None
        self.gmm: Optional[GaussianMixture] = None

    def fit(self, embeddings: np.ndarray) -> None:
        """
        Fit PCA + GMM on the embedding matrix.

        PCA is applied first to reduce dimensionality from 384 → 50.
        This is critical because GMM with covariance_type='full' has
        O(d²) parameters per component — at d=384 and k=20 that's
        ~2.9 M parameters, vs ~50 K at d=50.  The top 50 principal
        components retain >95% of variance for sentence embeddings.
        """
        print(f"[clustering] Fitting PCA ({self.pca_dims} dims) …")
        self.pca = PCA(n_components=self.pca_dims, random_state=self.random_state)
        reduced = self.pca.fit_transform(embeddings)

        print(f"[clustering] Fitting GMM (k={self.n_clusters}, covariance='full') …")
        self.gmm = GaussianMixture(
            n_components=self.n_clusters,
            covariance_type="full",  # maximum flexibility — captures elliptical clusters
            random_state=self.random_state,
            max_iter=300,
            n_init=5,  # multiple restarts to avoid local optima
        )
        self.gmm.fit(reduced)
        print(f"[clustering] GMM converged after {self.gmm.n_iter_} iterations")

    def get_memberships(self, embedding: np.ndarray, min_probability: float = 0.01) -> dict:
        """
        Get fuzzy cluster memberships for a single embedding.

        Parameters
        ----------
        embedding : np.ndarray
            A 1-D vector (shape (dim,)).
        min_probability : float
            Only return clusters with membership above this threshold.
            Default 1% filters noise while preserving meaningful
            secondary memberships.

        Returns
        -------
        dict
            {cluster_id: probability}, e.g. {0: 0.72, 1: 0.18, 3: 0.10}
        """
        reduced = self.pca.transform(embedding.reshape(1, -1))
        probs = self.gmm.predict_proba(reduced)[0]

        # Filter to significant memberships only
        memberships = {
            int(i): round(float(p), 4)
            for i, p in enumerate(probs)
            if p >= min_probability
        }
        return memberships

    def get_memberships_batch(self, embeddings: np.ndarray, min_probability: float = 0.01) -> list[dict]:
        """Batch version of get_memberships for efficiency."""
        reduced = self.pca.transform(embeddings)
        probs = self.gmm.predict_proba(reduced)

        all_memberships = []
        for prob_row in probs:
            memberships = {
                int(i): round(float(p), 4)
                for i, p in enumerate(prob_row)
                if p >= min_probability
            }
            all_memberships.append(memberships)
        return all_memberships

    def get_dominant_cluster(self, embedding: np.ndarray) -> int:
        """Return the cluster ID with the highest membership probability."""
        reduced = self.pca.transform(embedding.reshape(1, -1))
        return int(self.gmm.predict(reduced)[0])

    def get_dominant_clusters_batch(self, embeddings: np.ndarray) -> np.ndarray:
        """Batch version of get_dominant_cluster."""
        reduced = self.pca.transform(embeddings)
        return self.gmm.predict(reduced)

    # ──────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────

    def save(self, path: str = "./models/clusterer.pkl") -> None:
        """Serialise the fitted PCA + GMM to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"pca": self.pca, "gmm": self.gmm,
                         "n_clusters": self.n_clusters,
                         "pca_dims": self.pca_dims}, f)
        print(f"[clustering] Model saved to {path}")

    def load(self, path: str = "./models/clusterer.pkl") -> None:
        """Load a previously fitted model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.pca = data["pca"]
        self.gmm = data["gmm"]
        self.n_clusters = data["n_clusters"]
        self.pca_dims = data["pca_dims"]
        print(f"[clustering] Model loaded from {path} "
              f"(k={self.n_clusters}, pca_dims={self.pca_dims})")

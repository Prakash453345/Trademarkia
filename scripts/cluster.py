"""
cluster.py — One-Time Clustering Script

Runs the full clustering pipeline:
  1. Extract all embeddings from ChromaDB
  2. Run elbow analysis to find optimal k
  3. Fit GMM with the chosen k
  4. Update ChromaDB metadata with cluster assignments
  5. Save the fitted model to disk

Run once after ingestion:
    python scripts/cluster.py
"""

import sys
import os
import time
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless environments
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.vector_store import VectorStore
from src.clustering import FuzzyClusterer, find_optimal_clusters


def main():
    print("=" * 60)
    print("  Fuzzy Clustering Pipeline")
    print("=" * 60)

    # ── Step 1: Load embeddings from ChromaDB ────────────────────
    store = VectorStore()
    print(f"\n[cluster] Extracting embeddings from ChromaDB …")
    doc_ids, embeddings = store.get_all_embeddings()
    print(f"[cluster] Loaded {len(doc_ids):,} embeddings of dimension {embeddings.shape[1]}")

    # ── Step 2: Elbow analysis ───────────────────────────────────
    print("\n[cluster] Running elbow analysis …")
    analysis = find_optimal_clusters(embeddings, k_range=range(10, 35, 2))
    optimal_k = analysis["optimal_k"]

    # Save the elbow plot
    os.makedirs("./models", exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(analysis["k_values"], analysis["bic_scores"], "bo-")
    ax1.axvline(x=optimal_k, color="r", linestyle="--", label=f"Optimal k={optimal_k}")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("BIC Score")
    ax1.set_title("GMM BIC Score vs. Cluster Count")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(analysis["k_values"], analysis["silhouette_scores"], "go-")
    ax2.axvline(x=optimal_k, color="r", linestyle="--", label=f"Optimal k={optimal_k}")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Score vs. Cluster Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("./models/elbow_analysis.png", dpi=150)
    print(f"[cluster] Elbow plot saved to ./models/elbow_analysis.png")

    # ── Step 3: Fit final GMM ────────────────────────────────────
    print(f"\n[cluster] Fitting final GMM with k={optimal_k} …")
    t0 = time.time()
    clusterer = FuzzyClusterer(n_clusters=optimal_k)
    clusterer.fit(embeddings)
    fit_time = time.time() - t0
    print(f"[cluster] GMM fitting completed in {fit_time:.1f}s")

    # ── Step 4: Update ChromaDB metadata ─────────────────────────
    print("\n[cluster] Assigning clusters to documents …")
    dominant_clusters = clusterer.get_dominant_clusters_batch(embeddings)
    store.update_cluster_metadata_batch(
        doc_ids=doc_ids,
        dominant_clusters=dominant_clusters.tolist(),
    )

    # ── Step 5: Save model ───────────────────────────────────────
    clusterer.save("./models/clusterer.pkl")

    # ── Summary ──────────────────────────────────────────────────
    unique, counts = np.unique(dominant_clusters, return_counts=True)
    print("\n" + "=" * 60)
    print("  Clustering Summary")
    print("=" * 60)
    print(f"  Documents clustered : {len(doc_ids):,}")
    print(f"  Optimal k           : {optimal_k}")
    print(f"  Fitting time        : {fit_time:.1f}s")
    print(f"  Cluster distribution:")
    for cluster_id, count in zip(unique, counts):
        print(f"    Cluster {cluster_id:2d}: {count:5,} docs ({100 * count / len(doc_ids):.1f}%)")
    print("=" * 60)

    # Save analysis results as JSON for notebook use
    with open("./models/cluster_analysis.json", "w") as f:
        json.dump({
            "optimal_k": int(optimal_k),
            "k_values": analysis["k_values"],
            "bic_scores": analysis["bic_scores"],
            "silhouette_scores": analysis["silhouette_scores"],
            "cluster_sizes": {int(k): int(v) for k, v in zip(unique, counts)},
        }, f, indent=2)
    print("[cluster] Analysis saved to ./models/cluster_analysis.json")


if __name__ == "__main__":
    main()

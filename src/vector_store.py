"""
vector_store.py — ChromaDB Vector Store Abstraction

Provides persistent vector storage backed by ChromaDB, with methods for
bulk ingestion, similarity-based retrieval, and cluster metadata updates.

Design notes:
  • ChromaDB is chosen for its simplicity and built-in persistent storage.
    Unlike FAISS, it natively supports metadata filtering, which enables
    cluster-aware queries without maintaining a separate index.
  • The collection uses cosine similarity (ChromaDB's default for
    normalised embeddings) to stay consistent with the cache layer.
"""

import os
from typing import Optional

import chromadb
from chromadb.config import Settings
import numpy as np


class VectorStore:
    """
    Manages a ChromaDB collection for the 20 Newsgroups corpus.

    Each document is stored with its embedding and metadata:
      - category     : original 20 Newsgroups label
      - doc_id       : unique document identifier
      - cluster_id   : dominant fuzzy cluster (-1 before clustering)
      - memberships  : JSON string of cluster membership probabilities
    """

    COLLECTION_NAME = "newsgroups_corpus"

    def __init__(self, persist_dir: str = "./embeddings/chroma_db"):
        """
        Initialise (or reopen) the persistent ChromaDB client.

        Parameters
        ----------
        persist_dir : str
            Filesystem path where ChromaDB stores its data.  Defaults to
            ./embeddings/chroma_db so artefacts survive container restarts
            when the directory is bind-mounted.
        """
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # cosine distance for normalised vectors
        )
        print(f"[vector_store] Collection '{self.COLLECTION_NAME}' — "
              f"{self.collection.count()} documents")

    # ──────────────────────────────────────────────────────────────
    # Ingestion
    # ──────────────────────────────────────────────────────────────

    def ingest(self, df, embeddings: np.ndarray, batch_size: int = 500) -> int:
        """
        Bulk-insert documents and their embeddings into ChromaDB.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain columns: id, cleaned_text, category.
        embeddings : np.ndarray
            Shape (n_docs, dim).  Must align row-for-row with `df`.
        batch_size : int
            Number of documents per upsert call.  ChromaDB handles
            transactional batches internally; 500 is a safe ceiling.

        Returns
        -------
        int
            Total documents ingested.
        """
        ids = df["id"].tolist()
        documents = df["cleaned_text"].tolist()
        categories = df["category"].tolist()

        total = len(ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            self.collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end].tolist(),
                documents=documents[start:end],
                metadatas=[
                    {
                        "category": categories[i],
                        "doc_id": ids[i],
                        "cluster_id": -1,  # placeholder until clustering runs
                    }
                    for i in range(start, end)
                ],
            )
            print(f"  ingested {end}/{total}", end="\r")

        print(f"\n[vector_store] Ingestion complete — {self.collection.count()} docs in store")
        return self.collection.count()

    # ──────────────────────────────────────────────────────────────
    # Query / retrieval
    # ──────────────────────────────────────────────────────────────

    def query(
        self,
        embedding: np.ndarray,
        n_results: int = 10,
        filter_by_cluster: Optional[int] = None,
    ) -> list[dict]:
        """
        Retrieve the top-k most similar documents.

        Parameters
        ----------
        embedding : np.ndarray
            Query embedding (1-D, shape (dim,)).
        n_results : int
            Number of results to return.
        filter_by_cluster : int | None
            If provided, restrict search to documents in this cluster.
            This enables the cluster-aware cache optimisation: on a cache
            miss, we first search the dominant cluster, falling back to
            a global search only if fewer than n_results are found.

        Returns
        -------
        list[dict]
            Each dict: {id, document, category, cluster_id, distance}
        """
        where_filter = None
        if filter_by_cluster is not None:
            where_filter = {"cluster_id": filter_by_cluster}

        results = self.collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for i in range(len(results["ids"][0])):
            output.append({
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "category": results["metadatas"][0][i].get("category", ""),
                "cluster_id": results["metadatas"][0][i].get("cluster_id", -1),
                "distance": results["distances"][0][i],
            })
        return output

    # ──────────────────────────────────────────────────────────────
    # Cluster metadata updates
    # ──────────────────────────────────────────────────────────────

    def update_cluster_metadata(
        self, doc_id: str, dominant_cluster: int, memberships: dict
    ) -> None:
        """
        Update a document's cluster assignment after fuzzy clustering.

        Parameters
        ----------
        doc_id : str
            The document ID (e.g. "doc_42").
        dominant_cluster : int
            The cluster with the highest membership probability.
        memberships : dict
            Full membership distribution, e.g. {0: 0.72, 1: 0.18, 3: 0.10}.
            Stored as a string for ChromaDB metadata compatibility.
        """
        import json
        self.collection.update(
            ids=[doc_id],
            metadatas=[{
                "cluster_id": dominant_cluster,
                "memberships": json.dumps(memberships),
            }],
        )

    def update_cluster_metadata_batch(
        self, doc_ids: list[str], dominant_clusters: list[int], batch_size: int = 500
    ) -> None:
        """
        Batch-update cluster assignments for efficiency.

        Only updates the dominant cluster_id (not full memberships) to
        keep the batch call fast.  Full memberships can be stored via
        the single-document method if needed for analysis.
        """
        total = len(doc_ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            self.collection.update(
                ids=doc_ids[start:end],
                metadatas=[
                    {"cluster_id": int(dominant_clusters[i])}
                    for i in range(start, end)
                ],
            )
            print(f"  cluster metadata updated {end}/{total}", end="\r")
        print(f"\n[vector_store] Cluster metadata update complete")

    # ──────────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────────

    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self.collection.count()

    def get_all_embeddings(self) -> tuple[list[str], np.ndarray]:
        """
        Retrieve all document IDs and their embeddings.

        Used by the clustering pipeline to fit on the full corpus.
        """
        result = self.collection.get(include=["embeddings"])
        ids = result["ids"]
        embeddings = np.array(result["embeddings"])
        return ids, embeddings


# ──────────────────────────────────────────────────────────────────────
# CLI quick-test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    store = VectorStore()
    print(f"Document count: {store.count()}")

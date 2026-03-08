"""
embedder.py — Semantic Embedding Wrapper

Wraps the sentence-transformers library around the all-MiniLM-L6-v2 model
to provide a clean, reusable API for single and batch embedding.

──────────────────────────────────────────────────────────────────────────
Model choice justification (all-MiniLM-L6-v2):

  • Size : ~80 MB — small enough to load on a single CPU node
  • Dims : 384-dimensional output vectors
  • Quality: Achieves 95%+ of BERT-large's STS-Benchmark score
  • Speed : ~5× faster than BERT-base, making it practical for
            embedding a 20 K-document corpus in minutes, not hours
  • Source: Pretrained on 1 B+ sentence pairs via knowledge distillation

For a corpus of ~18 K documents (20 Newsgroups), this model provides the
best quality-per-compute tradeoff. Larger models (e.g. all-mpnet-base-v2)
offer marginal quality gains at 3× the latency — not worth it here.
──────────────────────────────────────────────────────────────────────────
"""

import numpy as np
from sentence_transformers import SentenceTransformer


class SemanticEmbedder:
    """
    Thin wrapper around SentenceTransformer for consistent embedding
    across ingestion, clustering, caching, and query-time.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Load the embedding model.

        Parameters
        ----------
        model_name : str
            HuggingFace hub identifier.  Default is MiniLM-L6-v2 for the
            reasons documented at module level.
        """
        print(f"[embedder] Loading model '{model_name}' …")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"[embedder] Model loaded — output dimension: {self.dimension}")

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    def embed_single(self, text: str) -> np.ndarray:
        """
        Embed a single text string.

        Returns a 1-D numpy array of shape (dimension,).
        Used at query time where latency matters more than throughput.
        """
        return self.model.encode(text, show_progress_bar=False)

    def embed_batch(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Embed a list of texts in mini-batches.

        Returns a 2-D numpy array of shape (n_texts, dimension).
        Uses show_progress_bar=True so the operator can monitor long
        ingestion runs (embedding 18 K docs takes ~3–5 minutes on CPU).

        Parameters
        ----------
        texts : list[str]
            Raw or cleaned document texts.
        batch_size : int
            Number of texts per forward pass.  64 is a safe default that
            balances GPU memory (if available) and throughput.
        """
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )


# ──────────────────────────────────────────────────────────────────────
# CLI quick-test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    embedder = SemanticEmbedder()
    sample = "Machine learning is a subset of artificial intelligence."
    vec = embedder.embed_single(sample)
    print(f"Embedded '{sample}'")
    print(f"  shape : {vec.shape}")
    print(f"  dtype : {vec.dtype}")
    print(f"  norm  : {np.linalg.norm(vec):.4f}")
    print(f"  first 5 dims: {vec[:5]}")

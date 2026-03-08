"""
preprocessing.py — Dataset Loading & Cleaning Pipeline

Loads the 20 Newsgroups dataset and applies a multi-stage cleaning pipeline
to produce high-quality, semantically meaningful text for embedding.

Each cleaning step is documented with a rationale explaining *why* it is
performed, not just *what* it does.
"""

import re
import pandas as pd
from sklearn.datasets import fetch_20newsgroups


# ──────────────────────────────────────────────────────────────────────
# Cleaning helpers
# ──────────────────────────────────────────────────────────────────────

def _strip_headers(text: str) -> str:
    """
    Remove Usenet email-style headers (From:, Subject:, Lines:, etc.).

    Rationale: Headers are structured metadata, not natural language.
    Including them would pollute embeddings with author names, email
    addresses, and line counts that have no semantic relationship to
    the document's topic.
    """
    # Headers appear at the top of each post, separated from the body
    # by a blank line. We find the first blank line and keep everything after.
    header_pattern = re.compile(r"^([\w-]+):.*$", re.MULTILINE)
    lines = text.split("\n")
    body_start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "":
            body_start = i + 1
            break
        if not header_pattern.match(stripped):
            # Non-header line encountered before a blank line — keep everything
            body_start = 0
            break
    return "\n".join(lines[body_start:])


def _remove_quoted_replies(text: str) -> str:
    """
    Remove lines that begin with '>' (quoted reply blocks).

    Rationale: Quoted text duplicates content from the parent post.
    If both parent and reply are in the corpus, the same content gets
    double-embedded, inflating similarity scores artificially.
    """
    return "\n".join(
        line for line in text.split("\n")
        if not line.strip().startswith(">")
    )


def _remove_urls(text: str) -> str:
    """
    Strip HTTP/HTTPS URLs and FTP links.

    Rationale: URLs are opaque identifiers. The embedding model (MiniLM)
    was not trained to derive semantic meaning from URL strings.
    """
    return re.sub(r"https?://\S+|ftp://\S+", "", text)


def _remove_emails(text: str) -> str:
    """
    Strip email addresses.

    Rationale: Similar to URLs — email addresses are identifiers, not
    semantic content. They also risk leaking PII into the vector space.
    """
    return re.sub(r"\S+@\S+\.\S+", "", text)


def _collapse_whitespace(text: str) -> str:
    """
    Replace runs of whitespace (spaces, tabs, newlines) with single spaces.

    Rationale: Normalised whitespace reduces token waste in the embedding
    model's 512-token context window and avoids tokenisation artefacts.
    """
    return re.sub(r"\s+", " ", text).strip()


def _truncate_to_max_tokens(text: str, max_tokens: int = 512) -> str:
    """
    Truncate text to approximately `max_tokens` tokens.

    Rationale: The all-MiniLM-L6-v2 model has a context window of 512
    tokens. Text beyond 512 tokens is silently ignored by the model,
    but still consumes processing time. By truncating early, we:
      1. Avoid wasted compute during embedding
      2. Keep the semantic focus on the document's opening content
         (which in newsgroup posts is usually the thesis / main point)

    We approximate 1 token ≈ 0.75 words (conservative for English).
    """
    words = text.split()
    max_words = int(max_tokens * 0.75)  # ~384 words ≈ 512 tokens
    return " ".join(words[:max_words])


# ──────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────

def clean_text(raw_text: str) -> str:
    """Apply the full cleaning pipeline to a single document."""
    text = _strip_headers(raw_text)
    text = _remove_quoted_replies(text)
    text = _remove_urls(text)
    text = _remove_emails(text)
    text = _collapse_whitespace(text)
    text = _truncate_to_max_tokens(text)
    return text


def load_and_clean_dataset(subset: str = "all") -> pd.DataFrame:
    """
    Load the 20 Newsgroups dataset and return a cleaned DataFrame.

    Parameters
    ----------
    subset : str
        One of 'train', 'test', or 'all'. Default 'all' to maximise
        corpus size for embedding quality.

    Returns
    -------
    pd.DataFrame
        Columns: [id, text, category, cleaned_text]
    """
    print("[preprocessing] Fetching 20 Newsgroups dataset …")
    dataset = fetch_20newsgroups(
        subset=subset,
        remove=(),  # keep raw text — we handle our own cleaning
        shuffle=False,
    )

    records = []
    for idx, (text, label_idx) in enumerate(zip(dataset.data, dataset.target)):

        # ── Filter: remove posts shorter than 100 chars ──────────
        # Rationale: Very short posts (e.g. "me too", "+1") carry
        # almost no semantic signal and would become near-zero vectors.
        if len(text.strip()) < 100:
            continue

        cleaned = clean_text(text)

        # After cleaning, the text may become too short — re-check
        if len(cleaned.strip()) < 50:
            continue

        category = dataset.target_names[label_idx]
        records.append({
            "id": f"doc_{idx}",
            "text": text,
            "category": category,
            "cleaned_text": cleaned,
        })

    df = pd.DataFrame(records)
    print(f"[preprocessing] Retained {len(df):,} documents out of {len(dataset.data):,} total")
    print(f"[preprocessing] Categories: {df['category'].nunique()}")
    print(f"[preprocessing] Avg cleaned length: {df['cleaned_text'].str.len().mean():.0f} chars")
    return df


# ──────────────────────────────────────────────────────────────────────
# CLI quick-test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_and_clean_dataset()
    print("\n── Sample ──")
    print(df.head())
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

"""Cosine-similarity helpers over the 300-d yearly spaces."""
from __future__ import annotations

import numpy as np
import pandas as pd


def normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def center_by_kind(m: np.ndarray, kinds) -> np.ndarray:
    """Subtract each kind's mean vector (e.g. bills vs firms vs legislators), then L2-normalize.

    Averaged word vectors of different text sources share a large source-specific
    offset (lobbying reports vs bill text), which pulls each kind into its own
    cluster. Removing each kind's mean leaves the topical direction, so a firm
    sits near the bills on its issues.
    """
    kinds = np.asarray(kinds)
    out = m.astype(np.float32, copy=True)
    for k in np.unique(kinds):
        sel = kinds == k
        out[sel] -= out[sel].mean(axis=0)
    return normalize(out)


def nearest(query: np.ndarray, matrix: np.ndarray, k: int = 10, exclude: int | None = None):
    """Indices and cosine similarities of the k rows of `matrix` closest to `query`."""
    q = query / (np.linalg.norm(query) or 1)
    sims = normalize(matrix) @ q
    if exclude is not None:
        sims[exclude] = -np.inf
    k = min(k, len(sims))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]


def word_neighbors(words: pd.DataFrame, vecs: np.ndarray, word: str, k: int = 10) -> pd.DataFrame:
    """The k words closest to `word` in one year's space (empty if not in vocabulary)."""
    hit = np.flatnonzero(words["word"].to_numpy() == word.lower().strip())
    if not len(hit):
        return pd.DataFrame(columns=["word", "count", "cosine"])
    idx, sims = nearest(vecs[hit[0]], vecs, k, exclude=int(hit[0]))
    out = words.iloc[idx][["word", "count"]].reset_index(drop=True)
    out["cosine"] = sims.round(3)
    return out

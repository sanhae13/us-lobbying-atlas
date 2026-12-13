"""Orthogonal Procrustes alignment of the yearly and quarterly word spaces.

Each Word2Vec model has its own arbitrary axes, so a word's vector in 2018 cannot
be compared with its vector in 2022 directly. For every period we find the
rotation R (orthogonal, 300x300) that best maps that period's vectors of shared
frequent "anchor" words onto the reference space (2022 yearly model):

    R = argmin ||A R - B||  subject to R^T R = I   ->   R = U V^T,  U S V^T = svd(A^T B)

A and B are the anchors' unit vectors in the two spaces. Rotations keep cosine
similarities inside a period unchanged; they only make periods comparable.
The rotations are prebuilt by scripts/18_align.py into data/embeddings/alignment.npz.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from legmap import load

REFERENCE = "2022"
N_ANCHORS = 5000


def periods(quarterly: bool = False) -> list[str]:
    if quarterly:
        return [f"{y}q{q}" for y in load.YEARS for q in (1, 2, 3, 4)]
    return [str(y) for y in load.YEARS]


def quarterly_dir() -> Path:
    return load.data_dir() / "embeddings" / "quarterly"


@lru_cache(maxsize=32)
def space(period: str) -> tuple[pd.DataFrame, np.ndarray]:
    """(word, count) frame and unit-length vectors of one period: '2019' or '2019q3'."""
    if "q" in period:
        words, m = load._with_vectors(quarterly_dir() / f"w2v_bill_{period}.parquet")
    else:
        words, m = load.word_vectors(int(period))
    return words, m / np.linalg.norm(m, axis=1, keepdims=True)


def unit(m: np.ndarray) -> np.ndarray:
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def procrustes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(a.T @ b)
    return u @ vt


def anchors(wa: pd.DataFrame, wb: pd.DataFrame, n: int = N_ANCHORS) -> list[str]:
    """The n words most frequent in both periods (by the smaller of the two counts)."""
    both = wa.merge(wb, on="word", suffixes=("_a", "_b"))
    both["c"] = np.minimum(both.count_a, both.count_b)
    return both.nlargest(n, "c").word.tolist()


def fit(period: str, reference: str = REFERENCE, n: int = N_ANCHORS) -> tuple[np.ndarray, dict]:
    wa, ma = space(period)
    wb, mb = space(reference)
    words = anchors(wa, wb, n)
    ia = pd.Series(range(len(wa)), index=wa.word)[words].to_numpy()
    ib = pd.Series(range(len(wb)), index=wb.word)[words].to_numpy()
    a, b = ma[ia], mb[ib]
    r = procrustes(a, b)
    stats = dict(anchors=len(words), cos_before=float((a * b).sum(1).mean()),
                 cos_after=float((unit(a @ r) * b).sum(1).mean()))
    return r.astype(np.float32), stats


@lru_cache(maxsize=1)
def rotations() -> dict[str, np.ndarray]:
    z = np.load(load.data_dir() / "embeddings" / "alignment.npz")
    return {k: z[k] for k in z.files}


def vector(word: str, period: str) -> np.ndarray | None:
    """The word's unit vector in period, rotated into the reference space (None if absent)."""
    words, m = space(period)
    idx = np.flatnonzero(words.word.to_numpy() == word)
    if not len(idx):
        return None
    return m[idx[0]] @ rotations()[period]


def trajectory(word: str, quarterly: bool = False, k: int = 8) -> pd.DataFrame:
    """Per period: count, cosine to the previous period and to the first period
    where the word appears (both after alignment), and its k nearest words in that period."""
    rows, first, prev = [], None, None
    for p in periods(quarterly):
        words, m = space(p)
        v = vector(word, p)
        if v is None:
            rows.append(dict(period=p, count=0, cos_prev=np.nan, cos_first=np.nan, neighbors=""))
            prev = None
            continue
        i = int(np.flatnonzero(words.word.to_numpy() == word)[0])
        sims = m @ m[i]
        sims[i] = -np.inf
        top = np.argsort(-sims)[:k]
        first = v if first is None else first
        rows.append(dict(period=p, count=int(words["count"].iloc[i]),
                         cos_prev=float(v @ prev) if prev is not None else np.nan,
                         cos_first=float(v @ first), neighbors=", ".join(words.word.to_numpy()[top])))
        prev = v
    return pd.DataFrame(rows)

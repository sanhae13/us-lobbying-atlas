"""Shared helpers for the release build scripts.

Every script takes --src (the original project folder, read-only) and
--out (the release folder). Nothing is ever written to --src.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

YEARS = list(range(2017, 2023))
DIM = 300


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="original project folder (read-only)")
    p.add_argument("--out", required=True, help="release folder")
    a = p.parse_args()
    return Path(a.src), Path(a.out)


def csv_or_zip(path: Path) -> Path:
    """Prefer the .csv; fall back to the same-named .zip next to it."""
    if path.exists():
        return path
    z = path.with_suffix(".zip")
    if z.exists():
        return z
    raise FileNotFoundError(path)


def parse_vec(s: str) -> np.ndarray:
    """Vectors were saved by pandas as '[ 1.2e-01 -3.4e-02 ...]' strings."""
    return np.array(s.strip("[]").split(), dtype=np.float32)


def vec_column(mat: np.ndarray) -> pa.Array:
    """(n, DIM) float matrix -> fixed_size_list<halffloat> column."""
    mat = np.asarray(mat, dtype=np.float16)
    return pa.FixedSizeListArray.from_arrays(pa.array(mat.reshape(-1)), mat.shape[1])


def write_parquet(df: pd.DataFrame, path: Path, vectors: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pandas(df, preserve_index=False)
    for name, mat in (vectors or {}).items():
        t = t.append_column(name, vec_column(mat))
    pq.write_table(t, path, compression="zstd")


def log(out: Path, step: str, **info):
    """Append one JSON line per output to build_log.jsonl (source for CLEANUP_LOG.md)."""
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, **info}
    for k, v in list(info.items()):
        if isinstance(v, Path):
            info[k] = v.as_posix()
    with open(out / "build_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n")
    print(json.dumps(info, ensure_ascii=False))


def size_mb(p: Path) -> float:
    return round(os.path.getsize(p) / 1e6, 2)

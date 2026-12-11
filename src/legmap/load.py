"""Read the files in data/ into pandas / numpy.

Everything the app and notebooks need goes through here, so file paths and
vector decoding live in one place. Vectors are stored as
fixed_size_list<float16>[300]; they come back as float32 matrices whose
rows line up with the returned DataFrame.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

YEARS = tuple(range(2017, 2023))
DIM = 300


def data_dir() -> Path:
    """data/ at the repo root, or LEGMAP_DATA if set."""
    env = os.environ.get("LEGMAP_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"


def _vectors(table) -> np.ndarray:
    col = table.column("vector").combine_chunks()
    flat = col.values.to_numpy(zero_copy_only=False)
    return flat.reshape(len(col), DIM).astype(np.float32)


def _with_vectors(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    t = pq.read_table(path)
    return t.drop(["vector"]).to_pandas(), _vectors(t)


@lru_cache(maxsize=len(YEARS))
def word_vectors(year: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Word2Vec vocabulary of one year: (word, count) frame and (n, 300) matrix."""
    if year not in YEARS:
        raise ValueError(f"year must be in {YEARS[0]}-{YEARS[-1]}")
    return _with_vectors(data_dir() / "embeddings" / f"w2v_bill_{year}.parquet")


@lru_cache(maxsize=None)
def firm_vectors() -> tuple[pd.DataFrame, np.ndarray]:
    return _with_vectors(data_dir() / "vectors" / "firm_year.parquet")


@lru_cache(maxsize=None)
def legislator_vectors() -> tuple[pd.DataFrame, np.ndarray]:
    return _with_vectors(data_dir() / "vectors" / "legislator_year.parquet")


@lru_cache(maxsize=None)
def bill_vectors() -> tuple[pd.DataFrame, np.ndarray]:
    return _with_vectors(data_dir() / "vectors" / "bill.parquet")


@lru_cache(maxsize=None)
def firms() -> pd.DataFrame:
    """Our firms (LDA clients grouped by name, scripts/12) with SEC CIK/SIC where matched (scripts/14)."""
    f = pd.read_csv(data_dir() / "meta" / "firms.csv")
    sec = pd.read_csv(data_dir() / "meta" / "firm_sec.csv", dtype={"cik": "Int64", "sic": "Int64"})
    return f.merge(sec[["firm_id", "cik", "ticker", "sic", "sic_description"]], on="firm_id", how="left")


@lru_cache(maxsize=None)
def legislators() -> pd.DataFrame:
    return pd.read_csv(data_dir() / "meta" / "legislators.csv")


@lru_cache(maxsize=None)
def bills() -> pd.DataFrame:
    return pd.read_parquet(data_dir() / "meta" / "bills.parquet")


@lru_cache(maxsize=None)
def issue_codes() -> pd.DataFrame:
    return pd.read_csv(data_dir() / "meta" / "issue_codes.csv").rename(
        columns={"Code": "code", "Description": "description"})


@lru_cache(maxsize=None)
def lobbying_issues() -> pd.DataFrame:
    return pd.read_parquet(data_dir() / "text" / "lobbying_issues.parquet")


@lru_cache(maxsize=None)
def edges(kind: str) -> pd.DataFrame:
    """kind: 'firm_bill', 'legislator_bill' or 'firm_legislator'."""
    return pd.read_csv(data_dir() / "graph" / f"edges_{kind}.csv")


@lru_cache(maxsize=None)
def connectedness() -> pd.DataFrame:
    return pd.read_csv(data_dir() / "analysis" / "firm_year_connectedness.csv")


def bill_url(bill_id: str) -> str:
    """'hr41-115' -> the bill's Congress.gov page."""
    kinds = {"hr": "house-bill", "s": "senate-bill", "hres": "house-resolution",
             "sres": "senate-resolution", "hjres": "house-joint-resolution",
             "sjres": "senate-joint-resolution", "hconres": "house-concurrent-resolution",
             "sconres": "senate-concurrent-resolution"}
    head, congress = bill_id.rsplit("-", 1)
    kind = head.rstrip("0123456789")
    number = head[len(kind):]
    return f"https://www.congress.gov/bill/{congress}th-congress/{kinds[kind]}/{number}"

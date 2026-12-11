"""Data for the issue-map tab: one year's points with labels, groups and neighbors.

Positions come from build/map_coords.parquet (scripts/08_map_coords.py).
Neighbors are always computed in the 300-d space, not from 2D distance.
"""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from legmap import load, vecs

# SIC major groups (first two digits) -> sector names; manufacturing (20-39) split by major group.
SIC_GROUPS = [
    (1, 9, "Agriculture"), (10, 14, "Mining, oil & gas"), (15, 17, "Construction"),
    (40, 47, "Transportation"), (48, 48, "Telecommunications"), (49, 49, "Utilities"),
    (50, 51, "Wholesale trade"), (52, 59, "Retail trade"), (60, 64, "Finance & insurance"),
    (65, 67, "Real estate & investment"), (70, 72, "Hotels & personal services"),
    (73, 73, "Software & business services"), (75, 79, "Other services"), (80, 80, "Health services"),
    (81, 89, "Professional services"), (91, 99, "Public administration"),
]
MANUFACTURING = {
    20: "Food", 21: "Tobacco", 22: "Textiles", 23: "Apparel", 24: "Wood", 25: "Furniture", 26: "Paper",
    27: "Printing & publishing", 28: "Chemicals & pharma", 29: "Petroleum refining", 30: "Rubber & plastics",
    31: "Leather", 32: "Stone, clay & glass", 33: "Primary metals", 34: "Fabricated metal",
    35: "Machinery & computers", 36: "Electronics", 37: "Transportation equipment",
    38: "Instruments & medical devices", 39: "Misc. manufacturing",
}
PARTY = {"D": "Democrat", "R": "Republican", "I": "Independent", "L": "Libertarian"}


def industry(sic) -> str:
    """SEC SIC code -> sector name; firms without an SEC match are "Other / unknown"."""
    if sic is None or pd.isna(sic):
        return "Other / unknown"
    g = int(sic) // 100
    if 20 <= g <= 39:
        return "Mfg: " + MANUFACTURING[g]
    return next((name for lo, hi, name in SIC_GROUPS if lo <= g <= hi), "Other / unknown")


def year_to_congress(year: int) -> int:
    return 115 + (year - 2017) // 2


def coords_path():
    return load.data_dir().parent / "build" / "map_coords.parquet"


@cache
def _coords() -> pd.DataFrame:
    return pd.read_parquet(coords_path())


@cache
def points(year: int) -> pd.DataFrame:
    """One row per point: kind, id, x, y, label, group, detail, url."""
    c = _coords()
    c = c[c.year == year].drop(columns="year").reset_index(drop=True)

    b = load.bills().set_index("bill_id")
    f = load.firms().set_index("firm_id")
    leg = load.legislators()
    leg = leg[leg.congress == year_to_congress(year)].drop_duplicates("bioguide_id").set_index("bioguide_id")
    leg_any = load.legislators().drop_duplicates("bioguide_id", keep="last").set_index("bioguide_id")

    parts = []
    m = c[c.kind == "bill"].copy()
    bb = b.reindex(m.id)
    m["label"] = [f"{i}: {t}" if isinstance(t, str) else i for i, t in zip(m.id, bb.title)]
    m["group"] = bb.policy_area.fillna("(no policy area)").str.capitalize().to_numpy()
    m["detail"] = bb.summary.fillna("").to_numpy()
    m["url"] = [load.bill_url(i) for i in m.id]
    parts.append(m)

    m = c[c.kind == "firm"].copy()
    ff = f.reindex(m.id)
    m["label"] = ff.name.fillna(m.id).to_numpy()
    m["group"] = [industry(n) for n in ff.sic]
    m["detail"] = [f"SIC {int(c)} {d}" if pd.notna(c) else "no SEC match"
                   for c, d in zip(ff.sic, ff.sic_description.fillna(""))]
    m["url"] = ""
    parts.append(m)

    m = c[c.kind == "legislator"].copy()
    ll = leg.reindex(m.id)
    ll = ll.fillna(leg_any.reindex(m.id))
    m["label"] = ll.name.fillna(m.id).to_numpy()
    m["group"] = ll.party.map(PARTY).fillna("Unknown").to_numpy()
    m["detail"] = (ll.chamber.fillna("").str.capitalize() + " · " + ll.state.fillna("")).to_numpy()
    m["url"] = [f"https://www.congress.gov/member/{i}" for i in m.id]
    parts.append(m)

    return pd.concat(parts, ignore_index=True)


@cache
def _year_vectors(year: int) -> np.ndarray:
    """300-d vectors aligned with points(year) rows, centered per kind (see vecs.center_by_kind)."""
    p = points(year)
    lookup = {}
    for kind, (df, mat), key in [("bill", load.bill_vectors(), "bill_id"),
                                 ("firm", load.firm_vectors(), "firm_id"),
                                 ("legislator", load.legislator_vectors(), "bioguide_id")]:
        sel = np.flatnonzero((df.year == year).to_numpy())
        lookup[kind] = (dict(zip(df[key].to_numpy()[sel], sel)), mat)
    out = np.empty((len(p), load.DIM), dtype=np.float32)
    for i, (kind, pid) in enumerate(zip(p.kind, p.id)):
        idx, mat = lookup[kind]
        out[i] = mat[idx[pid]]
    return vecs.center_by_kind(out, p.kind.to_numpy())


def neighbors(year: int, row: int, k: int = 10, kinds: tuple[str, ...] | None = None) -> pd.DataFrame:
    """The k points closest to points(year).iloc[row] by 300-d cosine similarity."""
    p, V = points(year), _year_vectors(year)
    sims = V @ V[row]
    sims[row] = -np.inf
    if kinds:
        sims[~p.kind.isin(kinds).to_numpy()] = -np.inf
    k = min(k, int(np.isfinite(sims).sum()))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    res = p.iloc[idx][["kind", "label", "group", "url"]].reset_index(drop=True)
    res.insert(0, "cosine", sims[idx].round(3))
    res["row"] = idx
    return res

"""Corrected 2017-22 legislator-year vectors, firm-legislator cosine and connectedness.

  python scripts/28_legislators_corrected.py

The paper's legislator vector = mean word vector (that year's model) over the pooled tokens of the
HR/S bills the member sponsored or cosponsored, introduced that year. Its token lookup
`bill_text.loc[bill_text.bill == "HR123"].values[0]` ignored the Congress, so it used the earliest
year's bill with that number. Here every bill uses its own row (bill number + year). Both versions are
computed: "paper" (to show it reproduces data/vectors/legislator_year.parquet) and "corrected".

Pooled-token mean = sum of per-bill in-vocab vector sums / total in-vocab tokens, so each bill_text
row is reduced to (sum vector, n) under every yearly model once.

Inputs: source/Data/bill_text.zip, source/Data/wv_bill_{y}.model, data/graph/edges_legislator_bill*.csv,
data/vectors/{firm_year,legislator_year}.parquet, data/graph/edges_firm_legislator.csv.
Outputs (source/118/build/corrected_2017_22/): legislator_year_corrected.parquet,
firm_legislator_cosine_corrected.parquet, firm_year_connectedness_corrected.csv, comparison.json.
"""
from __future__ import annotations

import ast
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from common import write_parquet  # noqa: E402

from legmap import load  # noqa: E402

OUT = ROOT / "source/118/build/corrected_2017_22"
YEARS = list(range(2017, 2023))


def unit(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def main():
    from gensim.models import Word2Vec
    t0 = time.time()
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    wv = {y: Word2Vec.load(f"source/Data/wv_bill_{y}.model").wv for y in YEARS}

    # per bill_text row: in-vocab sum and count under every yearly model
    keys, first_row = [], {}
    S = {y: [] for y in YEARS}
    N = {y: [] for y in YEARS}
    with zipfile.ZipFile(ROOT / "source/Data/bill_text.zip") as z, z.open("bill_text.csv") as fh:
        for ch in pd.read_csv(fh, chunksize=5000, usecols=["year", "bill", "tokenized"]):
            for yr, b, tok in ch.itertuples(index=False):
                words = [w for s in ast.literal_eval(tok) for w in s]
                i = len(keys)
                keys.append((b, int(yr)))
                first_row.setdefault(b, i)
                for y in YEARS:
                    ws = [w for w in words if w in wv[y].key_to_index]
                    N[y].append(len(ws))
                    S[y].append(wv[y][ws].sum(0) if ws else np.zeros(300, np.float32))
    S = {y: np.vstack(v).astype(np.float64) for y, v in S.items()}
    N = {y: np.array(v) for y, v in N.items()}
    row_of = {k: i for i, k in enumerate(keys)}
    print("bill_text rows", len(keys), round(time.time() - t0), "s", flush=True)

    # legislator-bill pairs (sponsor + cosponsor), HR/S, 115th-117th
    sp = pd.read_csv(ROOT / "data/graph/edges_legislator_bill.csv")
    co = pd.read_csv(ROOT / "data/graph/edges_legislator_bill_cosponsor.csv")
    rel = pd.concat([sp[["bioguide_id", "bill_id"]], co[["bioguide_id", "bill_id"]]]).drop_duplicates()
    h = rel.bill_id.str.extract(r"^([a-z]+)(\d+)-(\d+)$")
    rel = rel[h[0].isin(["hr", "s"]).values]
    h = h[h[0].isin(["hr", "s"])]
    rel["num"] = (h[0].str.upper() + h[1]).values
    rel["congress"] = h[2].astype(int).values
    # a bill's year = its bill_text row year (paper: billinfo `introduced`); congress (y-1787)//2
    yrs_of = {}
    for (b, yr), i in row_of.items():
        yrs_of.setdefault((b, (yr - 1787) // 2), []).append(yr)
    rel["year"] = [yrs_of.get((n, c), [None])[0] for n, c in zip(rel.num, rel.congress)]
    # the paper's legislator sample = congress.gov member lists per Congress (data/meta/legislators.csv),
    # which leave out the six non-voting delegates / resident commissioner
    mem = pd.read_csv(ROOT / "data/meta/legislators.csv")
    members = set(zip(mem.bioguide_id, mem.congress))
    nonmember = ~pd.Series([(b, c) in members for b, c in zip(rel.bioguide_id, rel.congress)], index=rel.index)
    delegates_dropped = sorted(rel.bioguide_id[nonmember].unique())
    rel = rel[~nonmember]
    unmatched = int(rel.year.isna().sum())
    rel = rel.dropna(subset=["year"])
    rel["year"] = rel.year.astype(int)

    out = {}
    for name in ("corrected", "paper"):
        rows, vecs = [], []
        for (bg, y), g in rel.groupby(["bioguide_id", "year"]):
            if name == "corrected":
                idx = [row_of[(n, y)] for n in g.num]
            else:
                idx = [first_row[n] for n in g.num if n in first_row]
            n = N[y][idx].sum()
            if n:
                rows.append(dict(bioguide_id=bg, year=y, n_bills=len(g), n_tokens=int(n)))
                vecs.append((S[y][idx].sum(0) / n).astype(np.float32))
        out[name] = (pd.DataFrame(rows), np.vstack(vecs))
    lv_new, LV_new = out["corrected"]
    write_parquet(lv_new, OUT / "legislator_year_corrected.parquet", {"vector": LV_new})

    # compare to the published (paper) legislator vectors
    old, OL = load.legislator_vectors()
    cmp = {"bill_text_rows": len(keys), "legislator_bill_pairs_unmatched": unmatched,
           "dropped_not_in_member_lists": delegates_dropped}
    per_year = {}
    for name, (lv, LV) in out.items():
        x = old.reset_index().merge(lv.reset_index(), on=["bioguide_id", "year"], suffixes=("_o", "_n"))
        c = (unit(OL[x.index_o.to_numpy()]) * unit(LV[x.index_n.to_numpy()])).sum(1)
        x["c"] = c
        for y, g in x.groupby("year"):
            per_year.setdefault(int(y), {})[name] = dict(
                n=len(g), cos_median=round(float(g.c.median()), 4), cos_min=round(float(g.c.min()), 4),
                share_ge_0999=round(float((g.c >= 0.999).mean()), 4))
        if name == "corrected":
            for y in YEARS:
                per_year[y]["old_only"] = int(((old.year == y) & ~old.bioguide_id.isin(lv.bioguide_id[lv.year == y])).sum())
                per_year[y]["new_only"] = int(((lv.year == y) & ~lv.bioguide_id.isin(old.bioguide_id[old.year == y])).sum())
    # share of bill lookups the paper resolved to another year's bill
    rel["first_year"] = [keys[first_row[n]][1] if n in first_row else None for n in rel.num]
    wrong = rel.assign(w=rel.first_year != rel.year).groupby("year").w.mean().round(4).to_dict()
    for y in YEARS:
        per_year[y]["paper_lookup_wrong_bill_share"] = wrong.get(y)
    cmp["legislator_vectors"] = per_year

    # cosine + connectedness with corrected legislator vectors (scripts/16 code)
    fy, FV = load.firm_vectors()
    e = pd.read_csv(ROOT / "data/graph/edges_firm_legislator.csv")
    Fn, Ln = unit(FV), unit(LV_new)
    fi = {k: i for i, k in enumerate(zip(fy.firm_id, fy.year))}
    li = {k: i for i, k in enumerate(zip(lv_new.bioguide_id, lv_new.year))}
    ia = np.array([fi.get(k, -1) for k in zip(e.firm_id, e.year)])
    ib = np.array([li.get(k, -1) for k in zip(e.bioguide_id, e.year)])
    ok = (ia >= 0) & (ib >= 0)
    cos = np.full(len(e), np.nan, dtype=np.float32)
    cos[ok] = (Fn[ia[ok]] * Ln[ib[ok]]).sum(1)
    e["cos_sim"] = cos.round(4)
    write_parquet(e, OUT / "firm_legislator_cosine_corrected.parquet")
    e["w"] = e.cos_sim * e.n_bills
    conn = (e.groupby(["firm_id", "year"])
            .agg(n_legislators=("bioguide_id", "nunique"), nonmissing=("cos_sim", "count"),
                 sum_cos=("cos_sim", "sum"), wsum_cos=("w", "sum"))
            .assign(ave_cosim=lambda x: x.sum_cos / x.n_legislators, wave_cosim=lambda x: x.wsum_cos / x.n_legislators)
            .reset_index().drop(columns=["sum_cos", "wsum_cos"]))
    conn.round(5).to_csv(OUT / "firm_year_connectedness_corrected.csv", index=False)

    # old vs corrected: edges and connectedness
    oe = pd.read_parquet(ROOT / "data/analysis/firm_legislator_cosine.parquet")
    m = oe.merge(e[["firm_id", "bioguide_id", "year", "cos_sim"]], on=["firm_id", "bioguide_id", "year"],
                 suffixes=("_old", "_new")).dropna(subset=["cos_sim_old", "cos_sim_new"])
    oc = load.connectedness()
    mc = oc.merge(conn, on=["firm_id", "year"], suffixes=("_old", "_new"))
    ce, cc = {}, {}
    for y, g in m.groupby("year"):
        d = g.cos_sim_new - g.cos_sim_old
        ce[int(y)] = dict(n=len(g), pearson=round(float(g.cos_sim_old.corr(g.cos_sim_new)), 4),
                          spearman=round(float(g.cos_sim_old.corr(g.cos_sim_new, method="spearman")), 4),
                          mean_abs_change=round(float(d.abs().mean()), 4), mean_change=round(float(d.mean()), 4),
                          mean_old=round(float(g.cos_sim_old.mean()), 4), mean_new=round(float(g.cos_sim_new.mean()), 4))
    for y, g in mc.groupby("year"):
        r = {}
        for v in ("ave_cosim", "wave_cosim"):
            a, b = g[f"{v}_old"], g[f"{v}_new"]
            r[v] = dict(mean_old=round(float(a.mean()), 4), mean_new=round(float(b.mean()), 4),
                        pearson=round(float(a.corr(b)), 4), spearman=round(float(a.corr(b, method="spearman")), 4))
        ro = g.ave_cosim_old.rank(pct=True)
        rn = g.ave_cosim_new.rank(pct=True)
        r["firm_years"] = len(g)
        r["rank_shift_gt_20pct"] = int(((ro - rn).abs() > 0.20).sum())
        r["rank_shift_gt_10pct"] = int(((ro - rn).abs() > 0.10).sum())
        r["top_decile_overlap"] = round(float(((ro > 0.9) & (rn > 0.9)).sum() / max(1, (ro > 0.9).sum())), 3)
        cc[int(y)] = r
    cmp["firm_legislator_cosine"] = ce
    cmp["connectedness"] = cc
    cmp["seconds"] = round(time.time() - t0)
    (OUT / "comparison.json").write_text(json.dumps(cmp, indent=1, default=str), encoding="utf-8")
    print(json.dumps(cmp, indent=1, default=str))


if __name__ == "__main__":
    main()

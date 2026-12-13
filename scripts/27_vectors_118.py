"""118th Congress step 3a validation + step 4b: firm-year, legislator-year, bill vectors, cosine, connectedness.

  python scripts/27_vectors_118.py [--skip-validation]

Rules (same code paths as the public pipeline):
  firm-year      scripts/16: mean word vector (that year's model) over legmap.lda.tokens(description)
                 + tokens(issue-code description), one copy per activity, words in the model vocab only
  bill           scripts/05: mean word vector over the bill's tokens in its intro year's model
  legislator-yr  paper (03 reads its output): mean word vector over the pooled tokens of the HR/S bills
                 the member sponsored or cosponsored, introduced that year (see validation for the check)
  cosine / connectedness  scripts/16 (ave_cosim, wave_cosim)

Validation (written to source/118/build/validation/):
  firm_2022    re-parse raw/lda/filings.jsonl -> 2022 activities with the same parser used for
               2023-24, rebuild 2022 firm-year tokens/vectors, compare with data/vectors/firm_year.parquet
  leg_2022     rebuild 2022 legislator vectors under several definitions and compare with
               data/vectors/legislator_year.parquet (the paper's vectors)
"""
from __future__ import annotations

import argparse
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
from legmap.lda import tokens  # noqa: E402

OUT = ROOT / "source/118/build"


def _parse_lda(*a, **k):
    """scripts/25_link_118.parse_lda (the scripts/11 parser), imported by path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("link_118", ROOT / "scripts/25_link_118.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.parse_lda(*a, **k)
VAL = OUT / "validation"


def w2v(rel: str):
    from gensim.models import Word2Vec
    return Word2Vec.load(rel).wv  # relative path: gensim fails on '[' in absolute paths


def firm_year(ac: pd.DataFrame, models: dict, code_tok: dict):
    """scripts/16 rule. ac: activities with year, firm_id, description, issue_code."""
    rows, vecs = [], []
    for y, wv in models.items():
        for fid, g in ac[ac.year == y].groupby("firm_id"):
            words = [w for desc, c in zip(g.description, g.issue_code)
                     for w in tokens(desc) + code_tok.get(c, []) if w in wv.key_to_index]
            if words:
                rows.append(dict(firm_id=fid, year=y, n_tokens=len(words)))
                vecs.append(wv[words].mean(0))
    return pd.DataFrame(rows), np.vstack(vecs).astype(np.float32)


def unit(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def mean_vec(words_lists, wv):
    words = [w for ws in words_lists for w in ws if w in wv.key_to_index]
    return (wv[words].mean(0), len(words)) if words else (None, 0)


def validate_firms(codes_tok):
    t0 = time.time()
    old_ff = pd.read_csv(ROOT / "data/lda/filing_firm.csv")
    old_f = pd.read_parquet(ROOT / "data/lda/filings.parquet", columns=["filing_uuid", "year"])
    keep = set(old_f.filing_uuid[old_f.year == 2022])
    f, ac = _parse_lda([ROOT / "raw/lda/filings.jsonl"], keep)
    ac = ac.merge(f[["filing_uuid", "year"]], on="filing_uuid").merge(old_ff, on="filing_uuid")
    cur_ac = pd.read_parquet(ROOT / "data/lda/activities.parquet")
    cur_ac = cur_ac[cur_ac.filing_uuid.isin(keep)]
    k = ["filing_uuid", "ordinal", "issue_code", "description"]
    same_acts = ac[k].merge(cur_ac[k], how="outer", indicator=True)._merge.value_counts().to_dict()
    fy, V = firm_year(ac, {2022: w2v("source/Data/wv_bill_2022.model")}, codes_tok)
    cur, CV = load.firm_vectors()
    m = cur.year == 2022
    cur, CV = cur[m].reset_index(drop=True), CV[m.values]
    x = fy.reset_index().merge(cur.reset_index(), on=["firm_id", "year"], how="outer", suffixes=("_new", "_cur"),
                               indicator=True)
    both = x[x._merge == "both"]
    cos = (unit(V[both.index_new.astype(int)]) * unit(CV[both.index_cur.astype(int)])).sum(1)
    res = dict(filings_2022=len(f), activities_rebuilt=len(ac), activities_current=len(cur_ac),
               activity_rows_match=same_acts,
               firm_years_new=len(fy), firm_years_current=len(cur), both=len(both),
               only_new=int((x._merge == "left_only").sum()), only_current=int((x._merge == "right_only").sum()),
               n_tokens_equal_share=float((both.n_tokens_new == both.n_tokens_cur).mean()),
               cosine_min=float(cos.min()), cosine_median=float(np.median(cos)),
               cosine_ge_0999_share=float((cos >= 0.999).mean()), seconds=round(time.time() - t0))
    return res


def bill_text_first_by_number(numbers: set) -> dict:
    """The paper's lookup: bill_text.loc[bill == b].values[0] -> first row (earliest year) per bill number."""
    first = {}
    with zipfile.ZipFile(ROOT / "source/Data/bill_text.zip") as z, z.open("bill_text.csv") as fh:
        for ch in pd.read_csv(fh, chunksize=20000, usecols=["year", "bill", "tokenized"]):
            for y, b, tok in ch.itertuples(index=False):
                if b in numbers and b not in first:
                    first[b] = (y, ast.literal_eval(tok))
    return first


def validate_legislators():
    """Which definition reproduces the paper's 2022 legislator vectors?"""
    t0 = time.time()
    wv = w2v("source/Data/wv_bill_2022.model")
    ref = pd.read_parquet(ROOT / "source/118/check/ref_2022.parquet")  # paper's 2022 bill_text rows
    tok22 = {b: [list(s) for s in t] for b, t in zip(ref.bill, ref.tokens)}
    bills = pd.read_parquet(ROOT / "data/meta/bills.parquet", columns=["bill_id", "bill_type", "introduced_date"])
    bills = bills[bills.bill_type.isin(["hr", "s"]) & bills.introduced_date.str.startswith("2022")]
    b22 = set(bills.bill_id)
    sp = pd.read_csv(ROOT / "data/graph/edges_legislator_bill.csv")
    co = pd.read_csv(ROOT / "data/graph/edges_legislator_bill_cosponsor.csv")
    sp, co = sp[sp.bill_id.isin(b22)], co[co.bill_id.isin(b22)]
    num = lambda bid: bid.split("-")[0].upper()  # noqa: E731  "hr123-117" -> "HR123"
    both = pd.concat([sp[["bioguide_id", "bill_id"]], co[["bioguide_id", "bill_id"]]]).drop_duplicates()
    first = bill_text_first_by_number({num(b) for b in b22})
    defs = {
        "sponsor_only": sp.groupby("bioguide_id").bill_id.apply(list),
        "sponsor_cosponsor": both.groupby("bioguide_id").bill_id.apply(list),
    }
    lv, L = load.legislator_vectors()
    m = lv.year == 2022
    lv, L = lv[m].reset_index(drop=True), unit(L[m.values])
    li = dict(zip(lv.bioguide_id, range(len(lv))))
    res = {}
    for name, lists in defs.items():
        for lookup in ("own_text", "paper_lookup_by_number"):
            cs = []
            for bg, bl in lists.items():
                if bg not in li:
                    continue
                if lookup == "own_text":
                    toks = [s for b in bl for s in tok22.get(num(b), [])]
                else:
                    toks = [s for b in bl for s in first.get(num(b), (0, []))[1]]
                v, n = mean_vec(toks, wv)
                if v is not None:
                    cs.append(float(unit(v[None])[0] @ L[li[bg]]))
            cs = np.array(cs)
            res[f"{name}|{lookup}"] = dict(n=len(cs), cos_median=round(float(np.median(cs)), 4),
                                           cos_ge_0999=round(float((cs >= 0.999).mean()), 4),
                                           cos_ge_099=round(float((cs >= 0.99).mean()), 4))
    first_years = pd.Series([y for y, _ in first.values()]).value_counts().sort_index().to_dict()
    res["paper_lookup_first_match_year_of_2022_numbers"] = first_years
    res["paper_legislators_2022"] = len(lv)
    res["seconds"] = round(time.time() - t0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-validation", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    VAL.mkdir(parents=True, exist_ok=True)
    (OUT / "vectors").mkdir(exist_ok=True)
    (OUT / "analysis").mkdir(exist_ok=True)
    codes = load.issue_codes().set_index("code").description.to_dict()
    code_tok = {c: tokens(s) for c, s in codes.items()}
    info = {"step": "27_vectors_118", "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    if not a.skip_validation:
        info["validation_firm_2022"] = validate_firms(code_tok)
        print(json.dumps(info["validation_firm_2022"], indent=1), flush=True)
        info["validation_legislator_2022"] = validate_legislators()
        print(json.dumps(info["validation_legislator_2022"], indent=1), flush=True)
        (VAL / "validation.json").write_text(json.dumps(
            {k: v for k, v in info.items() if k.startswith("validation")}, indent=1), encoding="utf-8")

    models = {y: w2v(f"source/118/build/models/wv_bill_{y}.model") for y in (2023, 2024)}

    # firm-year
    f = pd.read_parquet(OUT / "lda/filings_118.parquet", columns=["filing_uuid", "year"])
    ac = pd.read_parquet(OUT / "lda/activities_118.parquet").merge(f, on="filing_uuid")
    ac = ac.merge(pd.read_csv(OUT / "lda/filing_firm_118.csv")[["filing_uuid", "firm_id"]], on="filing_uuid")
    fy, FV = firm_year(ac, models, code_tok)
    write_parquet(fy, OUT / "vectors/firm_year_118.parquet", {"vector": FV})

    # bills
    t = pd.read_parquet("source/118/tokens_118.parquet", columns=["bill_id", "congress", "type", "number", "year", "tokens"])
    t["bid"] = t.type + t.number.astype(str) + "-" + t.congress.astype(str)
    tok = {}
    rows, vecs = [], []
    for bid, y, tk in zip(t.bid, t.year, t.tokens):
        sl = [list(s) for s in tk]
        tok[bid] = (int(y), sl)
        v, n = mean_vec(sl, models[int(y)])
        if v is not None:
            rows.append(dict(bill_id=bid, year=int(y), n_tokens=n))
            vecs.append(v)
    bv = pd.DataFrame(rows)
    write_parquet(bv, OUT / "vectors/bill_118.parquet", {"vector": np.vstack(vecs)})

    # legislator-year: sponsored + cosponsored HR/S bills introduced that year
    sp = pd.read_csv(OUT / "graph/edges_legislator_bill_118.csv")
    co = pd.read_csv(OUT / "graph/edges_legislator_bill_cosponsor_118.csv")
    rel = pd.concat([sp[["bioguide_id", "bill_id"]], co[["bioguide_id", "bill_id"]]]).drop_duplicates()
    rel = rel[rel.bill_id.isin(tok)]
    # drop non-voting delegates / resident commissioner: the paper's member lists left them out
    who = pd.read_csv(OUT / "meta/sponsors_govinfo_118.csv")
    deleg = set(who.bioguide_id[who.state.isin(["DC", "PR", "GU", "VI", "AS", "MP"])])
    rel = rel[~rel.bioguide_id.isin(deleg)]
    rel["year"] = rel.bill_id.map(lambda b: tok[b][0])
    lrows, lvecs = [], []
    for (bg, y), g in rel.groupby(["bioguide_id", "year"]):
        v, n = mean_vec([s for b in g.bill_id for s in tok[b][1]], models[y])
        if v is not None:
            lrows.append(dict(bioguide_id=bg, year=y, n_bills=len(g), n_tokens=n))
            lvecs.append(v)
    lv = pd.DataFrame(lrows)
    LV = np.vstack(lvecs).astype(np.float32)
    write_parquet(lv, OUT / "vectors/legislator_year_118.parquet", {"vector": LV})

    # cosine + connectedness (scripts/16)
    e = pd.read_csv(OUT / "graph/edges_firm_legislator_118.csv")
    Fn, Ln = unit(FV), unit(LV)
    fi = {k: i for i, k in enumerate(zip(fy.firm_id, fy.year))}
    li = {k: i for i, k in enumerate(zip(lv.bioguide_id, lv.year))}
    ia = np.array([fi.get(k, -1) for k in zip(e.firm_id, e.year)])
    ib = np.array([li.get(k, -1) for k in zip(e.bioguide_id, e.year)])
    ok = (ia >= 0) & (ib >= 0)
    cos = np.full(len(e), np.nan, dtype=np.float32)
    cos[ok] = (Fn[ia[ok]] * Ln[ib[ok]]).sum(1)
    e["cos_sim"] = cos.round(4)
    write_parquet(e, OUT / "analysis/firm_legislator_cosine_118.parquet")
    e["w"] = e.cos_sim * e.n_bills
    conn = (e.groupby(["firm_id", "year"])
            .agg(n_legislators=("bioguide_id", "nunique"), nonmissing=("cos_sim", "count"),
                 sum_cos=("cos_sim", "sum"), wsum_cos=("w", "sum"))
            .assign(ave_cosim=lambda x: x.sum_cos / x.n_legislators, wave_cosim=lambda x: x.wsum_cos / x.n_legislators)
            .reset_index().drop(columns=["sum_cos", "wsum_cos"]))
    conn.round(5).to_parquet(OUT / "analysis/firm_year_connectedness_118.parquet", index=False)

    # reference: same stats for 2017-22 from data/
    old_c = load.connectedness()
    info["counts"] = dict(
        firm_years=fy.groupby("year").size().to_dict(), firm_tokens_median=fy.groupby("year").n_tokens.median().to_dict(),
        bills_with_vector=bv.groupby("year").size().to_dict(), bills_without_vocab=int(len(t) - len(bv)),
        legislator_years=lv.groupby("year").size().to_dict(),
        firm_legislator_edges=e.groupby("year").size().to_dict(),
        edges_with_both_vectors=pd.Series(ok).groupby(e.year.values).sum().to_dict(),
        connectedness_rows=conn.groupby("year").size().to_dict(),
        ave_cosim_mean=conn.groupby("year").ave_cosim.mean().round(4).to_dict(),
        ave_cosim_mean_2017_22=old_c.groupby("year").ave_cosim.mean().round(4).to_dict(),
        cos_sim_median=e.groupby("year").cos_sim.median().round(4).to_dict())
    old_fy, _ = load.firm_vectors()
    old_lv, _ = load.legislator_vectors()
    info["counts"]["firm_years_2017_22"] = old_fy.groupby("year").size().to_dict()
    info["counts"]["firm_tokens_median_2017_22"] = old_fy.groupby("year").n_tokens.median().to_dict()
    info["counts"]["legislator_years_2017_22"] = old_lv.groupby("year").size().to_dict()
    with open(OUT / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info, default=str) + "\n")
    print(json.dumps(info["counts"], indent=1, default=str))


if __name__ == "__main__":
    main()

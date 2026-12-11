"""Step 16: firm vectors, firm-legislator links, cosine and connectedness from LDA data.

  python scripts/16_lda_vectors.py --src <original folder> --out .

Firm-year vector = mean word vector, in that year's bill Word2Vec model, of the
tokens of every lobbying activity the firm reported that year (description +
issue-code description, one copy per filing), with the same preprocessing as
the bill vectors (legmap.lda.tokens). The yearly models (Data/wv_bill_*.model)
are read from the original folder and are not redistributed.

Firm-legislator link: in year y, firm F lobbied on bill B (an LDA activity
names B) and legislator L sponsored or cosponsored B. n_bills = distinct bills
linking them. (This definition reproduces 99% of the earlier LobbyView-based
firm-legislator links when applied to the same firm-bill links.)
Cosine and connectedness follow step 06:
  ave_cosim  = sum(cos_sim) / n_legislators
  wave_cosim = sum(cos_sim * n_bills) / n_legislators

Writes
  data/vectors/firm_year.parquet           firm_id, year, n_tokens, vector (float16 x 300)
  data/graph/edges_firm_legislator.csv     firm_id, bioguide_id, year, n_bills
  data/analysis/firm_legislator_cosine.parquet
  data/analysis/firm_year_connectedness.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import write_parquet  # noqa: E402

from legmap import load  # noqa: E402
from legmap.lda import tokens  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from gensim.models import Word2Vec
    d = a.out / "data"
    f = pd.read_parquet(d / "lda/filings.parquet", columns=["filing_uuid", "year"])
    ac = pd.read_parquet(d / "lda/activities.parquet").merge(f, on="filing_uuid")
    ac = ac.merge(pd.read_csv(d / "lda/filing_firm.csv"), on="filing_uuid")
    codes = load.issue_codes().set_index("code").description.to_dict()

    rows, vecs = [], []
    for y in load.YEARS:
        wv = Word2Vec.load(str(a.src / f"Data/wv_bill_{y}.model")).wv
        code_tok = {c: tokens(s) for c, s in codes.items()}
        for fid, g in ac[ac.year == y].groupby("firm_id"):
            words = [w for desc, c in zip(g.description, g.issue_code)
                     for w in tokens(desc) + code_tok.get(c, []) if w in wv.key_to_index]
            if words:
                rows.append(dict(firm_id=fid, year=y, n_tokens=len(words)))
                vecs.append(wv[words].mean(0))
    fy = pd.DataFrame(rows)
    V = np.vstack(vecs).astype(np.float32)
    write_parquet(fy, d / "vectors/firm_year.parquet", {"vector": V})

    fb = pd.read_csv(d / "graph/edges_firm_bill.csv")
    sp = pd.concat([pd.read_csv(d / "graph/edges_legislator_bill.csv")[["bioguide_id", "bill_id"]],
                    pd.read_csv(d / "graph/edges_legislator_bill_cosponsor.csv")[["bioguide_id", "bill_id"]]])
    e = (fb.merge(sp, on="bill_id").groupby(["firm_id", "bioguide_id", "year"]).bill_id.nunique()
         .rename("n_bills").reset_index())
    e.to_csv(d / "graph/edges_firm_legislator.csv", index=False)

    lv, L = load.legislator_vectors()
    Fn = V / np.linalg.norm(V, axis=1, keepdims=True)
    Ln = L / np.linalg.norm(L, axis=1, keepdims=True)
    fi = {k: i for i, k in enumerate(zip(fy.firm_id, fy.year))}
    li = {k: i for i, k in enumerate(zip(lv.bioguide_id, lv.year))}
    ia = np.array([fi.get(k, -1) for k in zip(e.firm_id, e.year)])
    ib = np.array([li.get(k, -1) for k in zip(e.bioguide_id, e.year)])
    ok = (ia >= 0) & (ib >= 0)
    cos = np.full(len(e), np.nan, dtype=np.float32)
    cos[ok] = (Fn[ia[ok]] * Ln[ib[ok]]).sum(1)
    e["cos_sim"] = cos.round(4)
    write_parquet(e, d / "analysis/firm_legislator_cosine.parquet")
    e["w"] = e.cos_sim * e.n_bills
    conn = (e.groupby(["firm_id", "year"])
            .agg(n_legislators=("bioguide_id", "nunique"), nonmissing=("cos_sim", "count"),
                 sum_cos=("cos_sim", "sum"), wsum_cos=("w", "sum"))
            .assign(ave_cosim=lambda x: x.sum_cos / x.n_legislators, wave_cosim=lambda x: x.wsum_cos / x.n_legislators)
            .reset_index().drop(columns=["sum_cos", "wsum_cos"]))
    conn.round(5).to_csv(d / "analysis/firm_year_connectedness.csv", index=False)

    info = dict(step="16_lda_vectors", time=time.strftime("%Y-%m-%d %H:%M:%S"), firm_years=len(fy),
                firms_with_vector=int(fy.firm_id.nunique()), firm_legislator_edges=len(e),
                with_both_vectors=int(ok.sum()), connectedness_rows=len(conn))
    with open(a.out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

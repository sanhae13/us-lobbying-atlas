"""Compare scripts/23_tokenize_bills.py output for 2022 against the original bill_text.csv (2022 rows).

  python scripts/24_check_tokenizer_2022.py --new source/118/check/tokens_2022_iter1.parquet \
      --tag iter1

Writes source/118/check/compare_<tag>.json (+ per-bill csv) and prints a summary.
The 2022 reference rows are cached once in source/118/check/ref_2022.parquet.
"""
from __future__ import annotations

import argparse
import ast
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "source/118/check"
REF_ZIP = ROOT / "source/Data/bill_text.zip"
MODEL = ROOT / "source/Data/wv_bill_2022.model"
BILLINFO = [ROOT / "source/Data/congress/HR_117_billinfo.csv",
            ROOT / "source/Data/congress/S_117_billinfo.csv"]


def load_ref() -> pd.DataFrame:
    cache = CHECK / "ref_2022.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    parts = []
    with zipfile.ZipFile(REF_ZIP) as z, z.open("bill_text.csv") as f:
        for ch in pd.read_csv(f, chunksize=20000, usecols=["year", "quarter", "bill", "tokenized"]):
            parts.append(ch[ch["year"] == 2022])
    ref = pd.concat(parts, ignore_index=True)
    ref["tokens"] = ref["tokenized"].apply(ast.literal_eval)
    ref = ref.drop(columns="tokenized")
    ref.to_parquet(cache, index=False)
    return ref


def flat(t):
    return [w for s in t for w in s]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)

    ref = load_ref()
    ref["tokens"] = ref["tokens"].apply(lambda t: [list(s) for s in t])
    new = pd.read_parquet(a.new)
    new["tokens"] = new["tokens"].apply(lambda t: [list(s) for s in t])
    import os

    from gensim.models import Word2Vec
    os.chdir(ROOT)  # gensim/smart_open chokes on "[" in absolute paths
    vocab = set(Word2Vec.load(str(MODEL.relative_to(ROOT))).wv.index_to_key)

    res: dict = {"tag": a.tag}
    res["ref_rows"] = len(ref)
    res["ref_dup_bills"] = int(ref["bill"].duplicated().sum())
    ref_empty = ref["tokens"].apply(len) == 0
    res["ref_rows_without_text"] = int(ref_empty.sum())
    refd = ref[~ref["bill"].duplicated()].set_index("bill")
    newd = new.set_index("bill_id")

    R, N = set(refd.index), set(newd.index)
    R_text = set(refd.index[refd["tokens"].apply(len) > 0])
    res["coverage"] = {
        "ref_bills": len(R), "ref_bills_with_text": len(R_text), "new_bills": len(N),
        "both": len(R & N), "both_ref_has_text": len(R_text & N),
        "ref_only": len(R - N), "ref_only_with_text": len(R_text - N), "new_only": len(N - R),
    }
    # why are bills missing? cross-check with billinfo intro dates
    bi = pd.concat([pd.read_csv(p) for p in BILLINFO])
    bi["introduced"] = pd.to_datetime(bi["introduced"], errors="coerce")
    bi = bi.drop_duplicates("bill").set_index("bill")
    no = sorted(N - R)
    res["new_only_breakdown"] = {
        "not_in_billinfo": int(sum(b not in bi.index for b in no)),
        "billinfo_year_not_2022": int(sum(b in bi.index and bi.loc[b, "introduced"].year != 2022 for b in no)),
    }
    ro = sorted(R_text - N)
    res["ref_only_examples"] = ro[:15]
    res["new_only_examples"] = no[:15]

    rows = []
    for b in sorted(R_text & N):
        rt, nt = refd.loc[b, "tokens"], newd.loc[b, "tokens"]
        rf, nf = flat(rt), flat(nt)
        rs, ns = set(rf), set(nf)
        jac = len(rs & ns) / len(rs | ns) if rs | ns else 1.0
        rows.append({
            "bill": b,
            "ref_quarter": int(refd.loc[b, "quarter"]), "new_quarter": int(newd.loc[b, "quarter"]),
            "ref_n": len(rf), "new_n": len(nf),
            "ratio": len(nf) / len(rf) if rf else np.nan,
            "jaccard": jac,
            "exact_seq": rf == nf, "exact_sentences": rt == nt,
        })
    pb = pd.DataFrame(rows)
    pb.to_csv(CHECK / f"compare_{a.tag}_perbill.csv", index=False)
    res["per_bill"] = {
        "n": len(pb),
        "jaccard_median": float(pb["jaccard"].median()), "jaccard_mean": float(pb["jaccard"].mean()),
        "jaccard_p05": float(pb["jaccard"].quantile(0.05)),
        "jaccard_eq_1_share": float((pb["jaccard"] == 1).mean()),
        "exact_seq_share": float(pb["exact_seq"].mean()),
        "exact_sentences_share": float(pb["exact_sentences"].mean()),
        "ratio_median": float(pb["ratio"].median()), "ratio_p05": float(pb["ratio"].quantile(0.05)),
        "ratio_p95": float(pb["ratio"].quantile(0.95)),
        "quarter_match_share": float((pb["ref_quarter"] == pb["new_quarter"]).mean()),
        "total_tokens_ref": int(pb["ref_n"].sum()), "total_tokens_new": int(pb["new_n"].sum()),
    }
    # vocabulary over the full 2022 corpora (all bills in each)
    rv = {w for t in refd["tokens"] for s in t for w in s}
    nv = {w for t in newd["tokens"] for s in t for w in s}
    res["vocab"] = {
        "ref": len(rv), "new": len(nv), "both": len(rv & nv),
        "jaccard": len(rv & nv) / len(rv | nv),
        "model_vocab": len(vocab),
        "model_vocab_in_new": len(vocab & nv), "model_vocab_in_new_share": len(vocab & nv) / len(vocab),
        "model_vocab_in_ref": len(vocab & rv),
    }
    # model-vocab-sized check on common bills: min_count=5 vocab rebuilt from new corpus
    from collections import Counter
    cnt = Counter(w for t in newd["tokens"] for s in t for w in s)
    nv5 = {w for w, c in cnt.items() if c >= 5}
    res["vocab"]["new_min5"] = len(nv5)
    res["vocab"]["new_min5_vs_model_jaccard"] = len(nv5 & vocab) / len(nv5 | vocab)
    mism = pb[~pb["exact_seq"]].sort_values("jaccard")
    res["worst_examples"] = mism.head(10)[["bill", "ref_n", "new_n", "jaccard"]].to_dict("records")

    out = CHECK / f"compare_{a.tag}.json"
    out.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()

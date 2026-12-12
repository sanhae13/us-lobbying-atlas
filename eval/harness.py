"""Shared pieces of the retrieval evaluation: labelled queries, the app's search re-implemented
with every setting exposed, the bill-number routing we tested, and the metrics.

search settings (defaults = the app, legmap.rag.search)
  rrf_k=60    reciprocal rank fusion constant: score = wd/(rrf_k+dense_rank) + wb/(rrf_k+bm25_rank)
  wd, wb=1,1  weight of the dense and BM25 rankings
  pool=200    candidates taken from each ranking before fusion
  per_ref=2   at most this many documents of the same bill / firm-year (0 = no cap)
  k=20        documents passed on to the answer step
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from legmap.rag import _BILL_REF, _bill_token, tokenize  # noqa: E402  same tokenizer as the app

CACHE = ROOT / "build" / "rag" / "eval_cache"   # gitignored with build/rag
docs = pd.read_parquet(ROOT / "build" / "rag" / "docs.parquet")
KEY = np.where(docs.kind == "bill", "bill:" + docs.ref, docs.doc_id)   # chunks of a bill count as the bill
GROUP = (docs.kind + "|" + docs.ref + "|" + docs.year.astype(str)).to_numpy()
Q = [json.loads(line) for line in open(ROOT / "eval" / "queries.jsonl", encoding="utf-8")]
for q in Q:
    if "pattern" in q:
        q["relmask"] = docs.text.str.contains(q["pattern"], case=False, regex=True).to_numpy()
    else:
        q["relmask"] = np.isin(KEY, q["rel"])


def bm25_scores(texts=None, name="bm25_full"):
    """(n_queries, n_docs) BM25 scores, cached."""
    f = CACHE / f"{name}.npy"
    if f.exists():
        return np.load(f)
    from rank_bm25 import BM25Okapi
    bm = BM25Okapi([tokenize(t) for t in (docs.text if texts is None else texts)])
    S = np.stack([np.asarray(bm.get_scores(tokenize(q["q"])), dtype=np.float32) for q in Q])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, S)
    return S


def _ranks(scores, pool):
    top = np.argpartition(-scores, pool)[:pool]
    top = top[np.argsort(-scores[top])]
    return {int(i): r for r, i in enumerate(top, 1)}


def run(D, B, rrf_k=60, wd=1.0, wb=1.0, pool=200, per_ref=2, k=20, group=None):
    """Ranked document indices per query. D, B: dense / BM25 score matrices (None = not used)."""
    group = GROUP if group is None else group
    out = []
    for qi in range(len(Q)):
        dr = _ranks(D[qi], pool) if D is not None and wd > 0 else {}
        br = _ranks(B[qi], pool) if B is not None and wb > 0 and B[qi].max() > 0 else {}
        f = {i: wd / (rrf_k + dr.get(i, 1e9)) + wb / (rrf_k + br.get(i, 1e9)) for i in set(dr) | set(br)}
        order = sorted(f, key=f.get, reverse=True)
        if per_ref:
            seen, kept = {}, []
            for i in order:
                seen[group[i]] = seen.get(group[i], 0) + 1
                if seen[group[i]] <= per_ref:
                    kept.append(i)
            order = kept
        out.append(order[:k])
    return out


# ---- tested improvement: a bill number in the question goes straight to that bill
BILLNUM = docs.ref.where(docs.kind == "bill", "").str.split("-").str[0].to_numpy()
CONG = pd.to_numeric(docs.ref.where(docs.kind == "bill", "").str.split("-").str[1], errors="coerce").to_numpy()


def route_bills(text):
    """Documents of bills named in the question; a year (2021) or Congress (117th) narrows the match."""
    toks = [_bill_token(m) for m in _BILL_REF.finditer(text)]
    if not toks:
        return []
    idx = np.flatnonzero(np.isin(BILLNUM, toks))
    cong = {(int(y) - 1789) // 2 + 1 for y in re.findall(r"\b(20[12]\d)\b", text)}
    cong |= {int(c) for c in re.findall(r"\b(11[0-9])(?:th)?\b", text)}
    if cong:
        sel = idx[np.isin(CONG[idx], list(cong))]
        idx = sel if len(sel) else idx
    return list(idx[np.argsort(-CONG[idx])])


def run_routed(D, B, k=20, **kw):
    base = run(D, B, k=k + 20, **kw)
    out = []
    for q, r in zip(Q, base):
        top = route_bills(q["q"])
        out.append((top + [i for i in r if i not in set(top)])[:k])
    return out


def summary(res, relmasks=None):
    """hit@k / MRR@20 for the known-item sets A-D, precision@10/20 for E."""
    relmasks = relmasks or [q["relmask"] for q in Q]
    rows = []
    for q, rm, r in zip(Q, relmasks, res):
        rel = rm[r] if r else np.array([], bool)
        row = dict(set=q["set"])
        if q["set"] == "E_topic":
            row.update({"P@10": rel[:10].mean() if len(rel) else 0, "P@20": rel[:20].mean() if len(rel) else 0})
        else:
            for kk in (1, 5, 10, 20):
                row[f"hit@{kk}"] = float(rel[:kk].any())
            first = np.flatnonzero(rel)
            row["MRR"] = 1 / (first[0] + 1) if len(first) else 0.0
        rows.append(row)
    m = pd.DataFrame(rows).groupby("set").mean()
    s = {st: {c: round(float(v), 3) for c, v in r.dropna().items()} for st, r in m.iterrows()}
    known = m.drop(index="E_topic")
    s["known_item_avg"] = {c: round(float(known[c].mean()), 3) for c in ("hit@5", "hit@20", "MRR")}
    return s


def recall_at_k(res):
    """Share of known-item questions (A-D, averaged over groups) with a relevant doc anywhere in res."""
    rows = [(q["set"], float(q["relmask"][r].any())) for q, r in zip(Q, res) if q["set"] != "E_topic"]
    return round(float(pd.DataFrame(rows, columns=["set", "hit"]).groupby("set").hit.mean().mean()), 3)

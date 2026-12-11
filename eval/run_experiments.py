"""Retrieval experiments for the Ask tab. Run from the repo root after scripts/10_rag_index.py:

  pip install -r requirements-rag.txt
  python eval/run_experiments.py fusion            # full index, ~3 min
  python eval/run_experiments.py models            # 25k-doc subset, 4 models, ~45 min on 4 CPU cores
  python eval/run_experiments.py context graph     # prompt size and knowledge-graph checks, ~2 min

--model-dir points at a folder of locally saved models (<org>__<name>) when the Hugging Face hub
is not reachable. Results go to eval/results/*.json; docs/retrieval_eval.md discusses them.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import harness as h

OUT = h.ROOT / "eval" / "results"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
MODELS = [  # label, hub id, query prefix, document prefix
    ("bge-small-en-v1.5 (current)", "BAAI/bge-small-en-v1.5", BGE_PREFIX, ""),
    ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2", "", ""),
    ("e5-small-v2", "intfloat/e5-small-v2", "query: ", "passage: "),
    ("bge-base-en-v1.5", "BAAI/bge-base-en-v1.5", BGE_PREFIX, ""),
]


def load_model(hub_id, model_dir):
    from sentence_transformers import SentenceTransformer
    path = Path(model_dir) / hub_id.replace("/", "__") if model_dir else hub_id
    return SentenceTransformer(str(path), device="cpu")


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1), encoding="utf-8")


def fusion(a):
    """Settings of the hybrid search on the full index, with the app's bge-small vectors."""
    m = load_model(MODELS[0][1], a.model_dir)
    dense = np.load(h.ROOT / "build" / "rag" / "dense.npy").astype(np.float32)
    qs = [q["q"] for q in h.Q]
    D = m.encode([BGE_PREFIX + q for q in qs], normalize_embeddings=True) @ dense.T
    D0 = m.encode(qs, normalize_embeddings=True) @ dense.T
    B = h.bm25_scores()
    runs = {
        "current (RRF k=60, 1:1, pool 200, per_ref 2, k 20)": h.run(D, B),
        "dense only": h.run(D, None), "BM25 only": h.run(None, B),
        "no bge query prefix": h.run(D0, B),
        **{f"RRF k={x}": h.run(D, B, rrf_k=x) for x in (5, 20, 120)},
        **{f"weights dense:BM25 = {x}:{y}": h.run(D, B, wd=x, wb=y) for x, y in ((2, 1), (1, 2))},
        **{f"pool {x}": h.run(D, B, pool=x) for x in (50, 1000)},
        **{f"per_ref {x or 'off'}": h.run(D, B, per_ref=x) for x in (1, 3, 0)},
        "current + bill-number routing": h.run_routed(D, B),
        "RRF k=20 + bill-number routing": h.run_routed(D, B, rrf_k=20),
    }
    res = {n: h.summary(r) for n, r in runs.items()}
    # how the answer budget k changes recall (current settings)
    res["_recall_by_k"] = {k: h.summary(h.run(D, B, k=k))["known_item_avg"] for k in (5, 10, 20, 30, 50)}
    save("fusion", res)


def models(a):
    """Embedding models compared on a subset: all relevant documents + 25,000 random ones."""
    rng = np.random.default_rng(0)
    rel = np.zeros(len(h.docs), bool)
    for q in h.Q:
        if q["set"] != "E_topic":
            rel |= q["relmask"]
    sub = np.union1d(np.flatnonzero(rel), rng.choice(len(h.docs), 25000, replace=False))
    texts = h.docs.text.to_numpy()[sub].tolist()
    masks = [q["relmask"][sub] for q in h.Q]
    group = h.GROUP[sub]
    qs = [q["q"] for q in h.Q]
    B = h.bm25_scores(texts, "bm25_subset")
    res = {"n_docs": int(len(sub)), "BM25 only": h.summary(h.run(None, B, group=group), masks)}
    order = np.argsort([len(x) for x in texts])
    for label, hub, qp, dp in MODELS:
        m = load_model(hub, a.model_dir)
        t = time.time()
        E = np.empty((len(texts), m.get_embedding_dimension()), np.float32)
        E[order] = m.encode([dp + texts[i] for i in order], batch_size=64, normalize_embeddings=True)
        per1k = (time.time() - t) / len(texts) * 1000
        D = m.encode([qp + q for q in qs], normalize_embeddings=True) @ E.T
        res[label] = dict(dim=int(E.shape[1]), sec_per_1000_docs=round(per1k, 1),
                          dense_only=h.summary(h.run(D, None, group=group), masks),
                          hybrid=h.summary(h.run(D, B, group=group), masks),
                          hybrid_rrf20=h.summary(h.run(D, B, rrf_k=20, group=group), masks))
        save("models", res)
        print(label, res[label]["hybrid"]["known_item_avg"], flush=True)


def context(a):
    """Prompt size sent to Claude for different k and graph-expansion caps (about 4 characters per token)."""
    from legmap import rag
    m = load_model(MODELS[0][1], a.model_dir)
    dense = np.load(h.ROOT / "build" / "rag" / "dense.npy").astype(np.float32)
    D = m.encode([BGE_PREFIX + q["q"] for q in h.Q], normalize_embeddings=True) @ dense.T
    B = h.bm25_scores()
    res = {}
    for k in (10, 20, 30):
        runs = h.run(D, B, k=k)
        for mb in (0, 6, 12):
            toks, nf = [], []
            for r in runs:
                hits = h.docs.iloc[r]
                facts = rag.expand(hits, max_bills=mb) if mb else rag.expand(hits.iloc[0:0])
                p = rag.prompt("q", rag.sources(hits, facts))
                toks.append((len(p) + len(rag.SYSTEM)) / 4)
                nf.append(len(facts))
            res[f"k={k}, max_bills={mb}"] = dict(median_tokens=int(np.median(toks)),
                                                 p90_tokens=int(np.percentile(toks, 90)),
                                                 avg_graph_facts=round(float(np.mean(nf)), 1))
    save("context", res)


def graph(a):
    """Knowledge-graph edge statistics that affect what the Graph tab draws."""
    from legmap import graph as g
    e = g.edges()
    lk = e[e.rel == "linked"].groupby(["src", "dst"], as_index=False).weight.sum()
    ties = []
    for _, x in lk.groupby("src"):
        if len(x) > 10:
            w = np.sort(x.weight.to_numpy())[::-1]
            ties.append(((w == w[9]).sum(), w[9]))
    ties = np.array(ties)
    lb = e[e.rel == "lobbied"].groupby(["src", "dst"]).weight.sum()
    fpb = lb.groupby(level=1).size()
    c = pd.to_numeric(e[e.rel == "linked"].detail, errors="coerce")
    w = e[e.rel == "linked"].weight
    res = {
        "firm_legislator_pairs": int(len(lk)),
        "share_pairs_weight_ge": {t: round(float((lk.weight >= t).mean()), 3) for t in (2, 3, 5)},
        "firms_with_more_than_10_legislators": int(len(ties)),
        "share_where_10th_slot_ties_with_5_or_more": round(float((ties[:, 0] >= 5).mean()), 3),
        "median_legislators_tied_at_10th_slot": float(np.median(ties[:, 0])),
        "firm_bill_pairs": int(len(lb)),
        "firms_per_bill": {k: round(float(v), 1) for k, v in fpb.describe().items()},
        "share_bills_with_more_than_8_firms": round(float((fpb > 8).mean()), 3),
        "corr_linked_weight_vs_cosine": round(float(np.corrcoef(w[c.notna()], c.dropna())[0, 1]), 3),
    }
    save("graph", res)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("steps", nargs="+", choices=["fusion", "models", "context", "graph"])
    p.add_argument("--model-dir", default=None)
    a = p.parse_args()
    for s in a.steps:
        t = time.time()
        globals()[s](a)
        print(f"{s} done in {time.time() - t:.0f}s", flush=True)

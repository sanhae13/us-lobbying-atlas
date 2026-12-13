"""118th Congress step 4a: yearly (2023, 2024) and quarterly (8) Word2Vec models + Procrustes to 2022.

  python scripts/26_models_118.py

Corpus: source/118/tokens_118.parquet (HR + S introduced texts, paper tokenizer), sentences as stored.
Yearly settings = the paper's wv_bill_{year}.model: Word2Vec(vector_size=300, window=10, min_count=5,
  sg=1, workers=4), gensim defaults otherwise (epochs 5, negative 5, sample 1e-3, seed 1). All words kept.
Quarterly settings = scripts/17_quarterly_w2v.py (same + seed 42), words with count >= 30 written.
Alignment = legmap.align (orthogonal Procrustes onto the 2022 yearly space, 5,000 most frequent
  shared words), the same code scripts/18_align.py runs; float16 parquet vectors on both sides.
Writes source/118/build/embeddings/w2v_bill_{2023,2024}.parquet, quarterly/w2v_bill_{y}q{q}.parquet,
  models/wv_bill_{y}.model (full gensim models, for vector building), alignment_118.npz.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from common import write_parquet  # noqa: E402

from legmap import align, load  # noqa: E402

OUT = ROOT / "source/118/build"
KEEP_MIN = 30


def main():
    from gensim.models import Word2Vec
    os.chdir(ROOT)  # gensim/smart_open fails on '[' in absolute paths
    t = pd.read_parquet("source/118/tokens_118.parquet", columns=["bill_id", "year", "quarter", "tokens"])
    (OUT / "embeddings/quarterly").mkdir(parents=True, exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    info = {"step": "26_models_118", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "yearly": {}, "quarterly": {}}

    def sents(g):
        return [list(s) for tok in g.tokens for s in tok]

    for y, g in t.groupby("year"):
        t0 = time.time()
        ss = sents(g)
        m = Word2Vec(sentences=ss, vector_size=300, window=10, min_count=5, workers=4, sg=1)
        m.save(f"source/118/build/models/wv_bill_{y}.model")
        words = list(m.wv.index_to_key)
        df = pd.DataFrame({"word": words, "count": [m.wv.get_vecattr(w, "count") for w in words]})
        write_parquet(df, OUT / f"embeddings/w2v_bill_{y}.parquet", {"vector": m.wv.vectors})
        info["yearly"][int(y)] = dict(bills=len(g), sentences=len(ss), vocab=len(words),
                                      seconds=round(time.time() - t0))
        print(y, info["yearly"][int(y)], flush=True)

    for (y, q), g in t.groupby(["year", "quarter"]):
        t0 = time.time()
        ss = sents(g)
        m = Word2Vec(ss, vector_size=300, window=10, min_count=5, sg=1, epochs=5, negative=5,
                     sample=1e-3, seed=42, workers=max(1, (os.cpu_count() or 2) - 2))
        words = [w for w in m.wv.index_to_key if m.wv.get_vecattr(w, "count") >= KEEP_MIN]
        df = pd.DataFrame({"word": words, "count": [m.wv.get_vecattr(w, "count") for w in words]})
        write_parquet(df, OUT / f"embeddings/quarterly/w2v_bill_{y}q{q}.parquet", {"vector": m.wv[words]})
        info["quarterly"][f"{y}q{q}"] = dict(bills=len(g), sentences=len(ss), vocab=len(m.wv), kept=len(words),
                                             seconds=round(time.time() - t0))
        print(y, q, info["quarterly"][f"{y}q{q}"], flush=True)

    # Procrustes onto 2022 (legmap.align.anchors / procrustes, as in align.fit)
    wb, mb = align.space(align.REFERENCE)
    rot, stats = {}, {}
    periods = [str(y) for y in info["yearly"]] + list(info["quarterly"])
    for p in periods:
        path = OUT / ("embeddings/quarterly" if "q" in p else "embeddings") / f"w2v_bill_{p}.parquet"
        wa, ma = load._with_vectors(path)
        ma = align.unit(ma)
        words = align.anchors(wa, wb)
        ia = pd.Series(range(len(wa)), index=wa.word)[words].to_numpy()
        ib = pd.Series(range(len(wb)), index=wb.word)[words].to_numpy()
        a, b = ma[ia], mb[ib]
        r = align.procrustes(a, b)
        rot[p] = r.astype(np.float32)
        stats[p] = dict(anchors=len(words), cos_before=round(float((a * b).sum(1).mean()), 3),
                        cos_after=round(float((align.unit(a @ r) * b).sum(1).mean()), 3))
        print(p, stats[p], flush=True)
    np.savez_compressed(OUT / "embeddings/alignment_118.npz", **rot)
    info["alignment"] = stats
    with open(OUT / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info, default=str) + "\n")


if __name__ == "__main__":
    main()

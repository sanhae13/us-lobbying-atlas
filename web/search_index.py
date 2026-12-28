"""The Ask tab's search index, cut into files a browser can hold.

The Streamlit app kept 115 MB of vectors and a BM25 index in server memory. Here
  pq.bin, pq.books   each 384-d vector as 96 one-byte codes (product quantization), 14 MB in all
  t/<n>.z            keyword postings, sharded by term: a question loads only the shards of its words
  meta.z             year, kind, issue code, owner and length of every document
  d/<n>.json         document texts, 64 per file, loaded only for the results shown
Scores follow rank_bm25's BM25Okapi, so rankings match legmap.rag (tests/test_web.py).
"""
from __future__ import annotations

import gzip
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from legmap import load
from legmap.rag import tokenize

M, D = 96, 4  # codes per vector, dimensions per code
TERM_SHARDS = 512
DOCS_PER_FILE = 64
K1, B, EPSILON = 1.5, 0.75, 0.25  # rank_bm25 defaults


def quantize(dense: np.ndarray, sample: int = 20_000, rounds: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """(codes, codebooks): k-means with 256 centres in each group of D dimensions."""
    pick = np.random.default_rng(0).choice(len(dense), min(sample, len(dense)), replace=False)
    codes = np.empty((len(dense), M), np.uint8)
    books = np.empty((M, 256, D), np.float32)
    for m in range(M):
        part = dense[:, m * D:(m + 1) * D]
        x = part[pick]
        c = np.resize(x, (256, D)).copy()
        for _ in range(rounds):
            near = np.argmin((c * c).sum(1) - 2 * x @ c.T, axis=1)
            n = np.bincount(near, minlength=256)
            total = np.stack([np.bincount(near, x[:, j], 256) for j in range(D)], axis=1)
            c = np.where(n[:, None] > 0, total / np.maximum(n, 1)[:, None], c).astype(np.float32)
        codes[:, m] = np.argmin((c * c).sum(1) - 2 * part @ c.T, axis=1)
        books[m] = c
    return codes, books


def varint(n: int, out: bytearray):
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)


def postings(texts, out: Path, shard_of) -> tuple[np.ndarray, float]:
    """Writes t/<n>.z: u32 header length, JSON {term: [idf, documents, offset]}, then (gap, count) varints."""
    found = defaultdict(list)
    lengths = np.empty(len(texts), np.uint16)
    for i, text in enumerate(texts):
        toks = tokenize(text)
        lengths[i] = len(toks)
        for t, n in Counter(toks).items():
            found[t].append((i, n))
    N = len(texts)
    idf = {t: float(np.log(N - len(p) + 0.5) - np.log(len(p) + 0.5)) for t, p in found.items()}
    floor = EPSILON * sum(idf.values()) / len(idf)
    shards = [({}, bytearray()) for _ in range(TERM_SHARDS)]
    for t, p in found.items():
        head, body = shards[shard_of(t) % TERM_SHARDS]
        head[t] = [round(idf[t] if idf[t] >= 0 else floor, 6), len(p), len(body)]
        last = 0
        for i, n in p:
            varint(i - last, body)
            varint(n, body)
            last = i
    (out / "t").mkdir(parents=True, exist_ok=True)
    for i, (head, body) in enumerate(shards):
        h = json.dumps(head, separators=(",", ":")).encode()
        (out / "t" / f"{i}.z").write_bytes(gzip.compress(struct.pack("<I", len(h)) + h + body, 9, mtime=0))
    return lengths, float(lengths.mean())


def export(e, out: Path, docs: pd.DataFrame | None = None, dense: np.ndarray | None = None):
    """Returns (settings for core.json, bill_id -> (first document, number of documents))."""
    from web.export import fnv, write_json, write_z
    if docs is None:
        from web.fetch import search_index
        files = search_index()
        docs, dense = pd.read_parquet(files["docs.parquet"]), np.load(files["dense.npy"]).astype(np.float32)
    out.mkdir(parents=True, exist_ok=True)
    codes, books = quantize(dense)
    (out / "pq.bin").write_bytes(codes.tobytes())
    (out / "pq.books").write_bytes(books.tobytes())
    lengths, mean = postings(docs.text.tolist(), out, fnv)
    bill = (docs.kind == "bill").to_numpy()
    owner = [e.no["bill" if b else "firm"][r] for b, r in zip(bill, docs.ref)]
    issue = [e.no["issue"].get(i, 255) for i in docs.issue]
    write_z(out / "meta.z", np.array(owner, np.uint32), lengths, (docs.year - 2000).to_numpy(np.uint8),
            np.array(issue, np.uint8), bill.astype(np.uint8))
    for i in range(0, len(docs), DOCS_PER_FILE):
        d = docs.iloc[i:i + DOCS_PER_FILE]
        write_json(out / "d" / f"{i // DOCS_PER_FILE}.json", [[t, b] for t, b in zip(d.text, d.bill_ids)])
    doc_of = {}
    for i, r in enumerate(docs.ref[bill]):
        a, n = doc_of.get(r, (i, 0))
        assert a + n == i, "chunks of a bill must follow each other"
        doc_of[r] = (a, n + 1)
    # firm names as stored on the documents: rag.firm_mentions() looks for these in the question
    names = load.firms().set_index("firm_id").name
    assert set(docs.firm[~bill]) <= set(names), "firm names in the index differ from firms.csv"
    return dict(docs=len(docs), codes=M, dims=D, termShards=TERM_SHARDS, perFile=DOCS_PER_FILE, meanLength=mean,
                k1=K1, b=B, firms=[names[f] if f in names.index else "" for f in e.firms]), doc_of

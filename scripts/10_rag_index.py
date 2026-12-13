"""Step 10: search index for the Ask tab.

  pip install -r requirements-rag.txt
  python scripts/10_rag_index.py --out .            # about 30-60 min on a laptop CPU
  python scripts/10_rag_index.py --out . --limit 2000   # quick test build
  python scripts/10_rag_index.py --out . --pack --version v2   # dist/rag-index-v2.zip for a release

Documents
  bill    title + policy area + CRS summary. Summaries longer than CHUNK_CHARS
          are split on sentence ends into chunks; each chunk repeats the title.
          Bills with neither title nor summary are skipped.
  lobby   one lobbying issue description (firm, year, issue code), with the
          firm name and issue description prepended.

Writes build/rag/ (gitignored, rebuilt by this script):
  docs.parquet    doc_id, kind, ref, year, issue, area, firm, bill_ids, text
  dense.npy       (n_docs, 384) float16, L2-normalised sentence embeddings
  meta.json       model name, counts, build time

The keyword (BM25) index is built from docs.parquet when the app starts, so
it is not stored. Unlike the yearly Word2Vec spaces, these embeddings come
from one model for all years, so scores are comparable across years.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from legmap import load  # noqa: E402
from legmap.rag import EMBED_MODEL, rag_dir  # noqa: E402

CHUNK_CHARS = 1800
SENT_END = re.compile(r"(?<=[.;:])\s+(?=[A-Z(])")


def chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split on sentence ends into pieces of at most ~size characters."""
    if len(text) <= size:
        return [text]
    out, cur = [], ""
    for sent in SENT_END.split(text):
        if cur and len(cur) + len(sent) + 1 > size:
            out.append(cur)
            cur = ""
        while len(sent) > size:  # one huge sentence: hard cut
            out.append(sent[:size])
            sent = sent[size:]
        cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out


def bill_docs() -> pd.DataFrame:
    b = load.bills()
    rows = []
    for r in b.itertuples(index=False):
        title = r.title if isinstance(r.title, str) else ""
        summary = r.summary if isinstance(r.summary, str) else ""
        if not title and not summary:
            continue
        area = r.policy_area if isinstance(r.policy_area, str) else ""
        year = int(str(r.introduced_date)[:4])
        head = f"{r.bill_id}: {title}" if title else r.bill_id
        if area:
            head += f" [{area}]"
        parts = chunks(summary) if summary else [""]
        for i, part in enumerate(parts):
            rows.append(dict(doc_id=f"bill:{r.bill_id}#{i}", kind="bill", ref=r.bill_id, year=year,
                             issue="", area=area, firm="", bill_ids=r.bill_id,
                             text=f"{head}\n{part}".strip()))
    return pd.DataFrame(rows)


def lobby_docs() -> pd.DataFrame:
    li = load.lobbying_issues()
    names = load.firms().set_index("firm_id").name
    codes = load.issue_codes().set_index("code").description
    d = li.assign(firm=li.firm_id.map(names).fillna(""),
                  desc=li.issue_code.map(codes).fillna(""))
    text = (d.firm + " (" + d.year.astype(str) + ", " + d.issue_code + " " + d.desc + "): "
            + d.issue_text.str.strip())
    return pd.DataFrame(dict(
        doc_id="lobby:" + d.firm_id + ":" + d.year.astype(str) + ":" + d.issue_code
               + ":" + d.groupby(["firm_id", "year", "issue_code"]).cumcount().astype(str),
        kind="lobby", ref=d.firm_id, year=d.year.astype(int), issue=d.issue_code, area="",
        firm=d.firm, bill_ids=d.bill_ids.fillna(""), text=text))


def pack(root: Path, version: str):
    import hashlib
    import zipfile
    src, dist = rag_dir(root), root / "dist"
    dist.mkdir(exist_ok=True)
    z = dist / f"rag-index-{version}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("docs.parquet", "dense.npy", "meta.json"):
            zf.write(src / name, name)
    print(z, round(z.stat().st_size / 2**20, 1), "MB", "sha256", hashlib.sha256(z.read_bytes()).hexdigest())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="index only the first N docs of each kind")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--pack", action="store_true",
                    help="only zip the built index into dist/ for a GitHub release and print its sha256")
    ap.add_argument("--version", default="v2", help="release name for --pack: dist/rag-index-<version>.zip")
    a = ap.parse_args()
    if a.pack:
        return pack(a.out, a.version)
    t0 = time.time()

    bills, lobby = bill_docs(), lobby_docs()
    if a.limit:
        bills, lobby = bills.head(a.limit), lobby.head(a.limit)
    docs = pd.concat([bills, lobby], ignore_index=True)
    assert docs.doc_id.is_unique
    print(f"{len(bills):,} bill chunks, {len(lobby):,} lobbying docs", flush=True)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    order = docs.text.str.len().sort_values().index  # similar lengths per batch = less padding
    emb = model.encode(docs.text[order].tolist(), batch_size=a.batch, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True)
    dense = np.empty_like(emb)
    dense[order] = emb

    out = rag_dir(a.out)
    out.mkdir(parents=True, exist_ok=True)
    docs.to_parquet(out / "docs.parquet", index=False)
    np.save(out / "dense.npy", dense.astype(np.float16))
    info = dict(step="10_rag_index", time=time.strftime("%Y-%m-%d %H:%M:%S"), model=EMBED_MODEL,
                bill_chunks=len(bills), bills=int(bills.ref.nunique()), lobbying_docs=len(lobby),
                dim=int(dense.shape[1]), limit=a.limit, minutes=round((time.time() - t0) / 60, 1),
                mb=round(sum(f.stat().st_size for f in out.iterdir()) / 2**20, 1))
    (out / "meta.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    if not a.limit:
        with open(a.out / "build_log.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(info) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

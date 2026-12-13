"""Step 18: Procrustes rotations that make yearly and quarterly word spaces comparable.

  python scripts/18_align.py --out .

Every period (6 years, 24 quarters if data/embeddings/quarterly/ exists) is
rotated onto the 2022 yearly space using the 5,000 most frequent shared words
(legmap.align). Writes data/embeddings/alignment.npz (one 300x300 float32 matrix
per period) and logs the anchors' mean cosine before and after rotation.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from legmap import align  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ps = align.periods()
    if align.quarterly_dir().exists():
        ps += [p for p in align.periods(quarterly=True) if (align.quarterly_dir() / f"w2v_bill_{p}.parquet").exists()]
    rot, stats = {}, {}
    for p in ps:
        rot[p], s = align.fit(p)
        stats[p] = {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()}
        print(p, stats[p], flush=True)
    path = a.out / "data/embeddings/alignment.npz"
    np.savez_compressed(path, **rot)
    info = dict(step="18_align", time=time.strftime("%Y-%m-%d %H:%M:%S"), reference=align.REFERENCE,
                periods=len(rot), stats=stats, size_mb=round(path.stat().st_size / 1e6, 2))
    with open(a.out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")


if __name__ == "__main__":
    main()

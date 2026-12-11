"""Step 8: yearly 2D coordinates for the issue map.

For each year, the bills of that year are laid out with UMAP (cosine metric,
fixed seed). Firms and legislators are then placed on that bill map, each at
the similarity-weighted centre of its K_PLACE most similar bills, so a firm
appears in the region of the bills its lobbying text resembles.

Vectors are centred per kind first (vecs.center_by_kind), the same transform
the app uses for its neighbor lists. Projecting all three kinds jointly with
UMAP was tried and put firms on an island of their own, because lobbying
reports and bill texts differ in style more than in topic.
Layouts of different years are unrelated: never compare positions across years.

  python scripts/08_map_coords.py --out .

Writes build/map_coords.parquet: kind (bill|firm|legislator), id, year, x, y.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from legmap import load, vecs  # noqa: E402

PARAMS = dict(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42,
              compatibility_layout=True)  # pin the 0.5.x layout so reruns match
K_PLACE = 10


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=".", help="repo root")
    out = Path(p.parse_args().out)
    import umap  # slow import; only needed here

    sets = {"bill": (load.bill_vectors(), "bill_id"),
            "firm": (load.firm_vectors(), "firm_id"),
            "legislator": (load.legislator_vectors(), "bioguide_id")}
    frames = []
    for year in load.YEARS:
        ids, mats = [], []
        for kind, ((df, m), key) in sets.items():
            sel = (df.year == year).to_numpy()
            ids.append(pd.DataFrame({"kind": kind, "id": df.loc[sel, key].to_numpy()}))
            mats.append(m[sel])
        f, X = pd.concat(ids, ignore_index=True), np.vstack(mats)
        t0 = time.time()
        X = vecs.center_by_kind(X, f.kind.to_numpy())  # same transform the app uses for neighbors
        is_bill = (f.kind == "bill").to_numpy()
        xy = np.zeros((len(f), 2), dtype=np.float32)
        xy[is_bill] = umap.UMAP(**PARAMS).fit_transform(X[is_bill])
        B, bxy = X[is_bill], xy[is_bill]
        S = X[~is_bill] @ B.T
        top = np.argpartition(-S, K_PLACE, axis=1)[:, :K_PLACE]
        w = np.clip(np.take_along_axis(S, top, axis=1), 1e-6, None)
        xy[~is_bill] = (bxy[top] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
        f["year"], f["x"], f["y"] = year, xy[:, 0].astype("float32"), xy[:, 1].astype("float32")
        frames.append(f)
        print(f"{year}: {len(f):,} points in {time.time() - t0:.0f}s", flush=True)

    res = pd.concat(frames, ignore_index=True)
    path = out / "build" / "map_coords.parquet"
    path.parent.mkdir(exist_ok=True)
    res.to_parquet(path, index=False, compression="zstd")
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "step": "08_map_coords", "output": "build/map_coords.parquet",
            "rows": len(res), "params": {**PARAMS, "k_place": K_PLACE}, "size_mb": round(path.stat().st_size / 1e6, 2)}
    with open(out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()

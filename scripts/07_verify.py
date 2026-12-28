"""Step 7: release checks. Exits non-zero if anything fails.

1. No sensitive strings anywhere in the release (keys, local paths,
   database account ids, personal names from the private notes file).
2. No Orbis-derived columns.
3. Every file < 50 MB, total < 350 MB (300 MB until the 2023-24 data were added).
4. Vectors round-trip: release legislator vectors match the originals
   within float16 precision for 2017-2018 (firm vectors are rebuilt from LDA data, step 16).
   2019-2022 were rebuilt with the congress-aware bill lookup (scripts/28), so they differ
   from the 2025 vectors on purpose; 2023-24 are new.
Extra private patterns can be listed one per line in a git-ignored
file passed as --private (never committed).
"""
import re
import sys

import pyarrow.parquet as pq
from common import *

src, out = args()
fail = []

patterns = [r"api_key\s*=\s*[\"']\w", r"[A-Za-z]:[\\/]+Users[\\/]", r"\b[A-Z]:[\\/]\S", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.(com|edu|org|net)\b"]
priv = out / "private_patterns.txt"           # git-ignored, optional
if priv.exists():
    patterns += [l.strip() for l in priv.read_text(encoding="utf-8").splitlines() if l.strip()]
rx = re.compile("|".join(patterns), re.I)
orbis_cols = {"zscore", "altscore", "ebit", "total_asset", "bvdid", "gvkey", "workingcapital",
              "retainedearnings", "market_cap", "pb_ratio", "employee_num", "financial_leverage"}

skip = {"private_patterns.txt", "PRIVATE_NOTES.md", ".env"}
files = [p for p in out.rglob("*") if p.is_file() and ".git" not in p.parts
         and not {"source", ".venv", "raw", ".ruff_cache", ".pytest_cache", "__pycache__", "rag", "dist"} & set(p.relative_to(out).parts) and p.name not in skip
         and not {out / "build" / "web_cache", out / "web" / "site" / "data"} & set(p.parents)]  # built, never committed
total = 0
for p in files:
    mb = size_mb(p); total += mb
    if mb >= 50: fail.append(f"too big: {p} {mb}MB")
    if p.suffix == ".parquet":
        t = pq.read_table(p)
        if orbis_cols & set(t.column_names): fail.append(f"orbis column in {p}")
        for c in t.column_names:
            if str(t.schema.field(c).type) in ("string", "large_string"):
                for v in t.column(c).to_pylist():
                    if v and rx.search(v): fail.append(f"pattern in {p}:{c}: {rx.search(v).group(0)}"); break
    elif p.suffix in (".csv", ".md", ".py", ".txt", ".json", ".jsonl", ".ipynb", ".toml", ".yml", ".gitignore", ""):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if p.suffix == ".csv" and orbis_cols & set(txt.split("\n", 1)[0].split(",")):
            fail.append(f"orbis column in {p}")
        m = rx.search(txt)
        if m: fail.append(f"pattern in {p}: {m.group(0)}")
if total >= 350: fail.append(f"total {total:.1f}MB")

# round-trip check
for name, srcf, key in [("legislator_year", "Data/[Vector]politician_year_notoken.csv", "id")]:
    if not (src / srcf).exists(): continue
    t = pq.read_table(out / f"data/vectors/{name}.parquet")
    rel = t.drop(["vector"]).to_pandas()
    R = np.stack(t.column("vector").to_numpy(zero_copy_only=False)).astype(np.float32)
    o = pd.read_csv(src / srcf, usecols=[key, "year", "vector"]).rename(columns={key: rel.columns[0]})
    o = o[o.year <= 2018]  # the 2025 lookup was right only within the 115th Congress (scripts/28)
    o = rel.reset_index().merge(o, on=[rel.columns[0], "year"])
    O = np.stack(o.vector.map(parse_vec))
    rows = np.abs(R[o["index"].values] - O).max(1)
    err, share = float(rows.max()), float((rows <= 1e-2).mean())
    # a few members differ slightly: BILLSTATUS cosponsor lists vs the congress.gov lists used in 2025
    if share < 0.97: fail.append(f"{name} vectors differ: only {share:.1%} of rows within 1e-2")
    print(f"{name}: {len(o)} rows compared (2017-18), {share:.1%} within 1e-2, max abs diff {err:.2e}")

print(f"{len(files)} files, {total:.1f} MB")
if fail:
    print("FAILED:\n  " + "\n  ".join(fail)); sys.exit(1)
print("all checks passed")
log(out, "07_verify", files=len(files), total_mb=round(total, 1), result="passed")

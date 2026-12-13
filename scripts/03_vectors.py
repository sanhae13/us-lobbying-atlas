"""Step 3: legislator-year vectors + legislator list.

(Firm vectors are built from LDA filings in step 16.)
Legislator vector = mean word vector of bills the member sponsored or cosponsored that year
(the 2025 project's definition). These 2025 vectors were replaced by scripts/28 (congress-aware
bill lookup); this step is kept to document where the originals came from.
Token lists, raw text and the "general" (1B-word) variant are dropped.
All-zero vectors (no usable text) are dropped.
"""
from common import *

src, out = args()
# legislators (list from congress.gov member lists, 115th-117th)
rows = []
for f in sorted((src / "Data/congress").glob("*_legislator.csv")):
    name = Path(f).name                       # e.g. HR_115_legislator.csv
    chamber, congress = name.split("_")[0], int(name.split("_")[1])
    d = pd.read_csv(f)
    d["chamber"] = "house" if chamber == "HR" else "senate"
    d["congress"] = congress
    rows.append(d[["id", "name", "last", "party", "state", "chamber", "congress"]])
leg = pd.concat(rows).rename(columns={"id": "bioguide_id", "last": "last_name"})
p = out / "data/meta/legislators.csv"
leg.to_csv(p, index=False)
log(out, "03_vectors", output=p.relative_to(out), rows=len(leg),
    inputs=["Data/congress/*_legislator.csv"], size_mb=size_mb(p))

py = pd.read_csv(src / "Data/[Vector]politician_year_notoken.csv", usecols=["id", "year", "vector"])
V = np.stack(py.vector.map(parse_vec))
keep = np.abs(V).sum(1) > 0
py, V = py[keep].rename(columns={"id": "bioguide_id"}), V[keep]
p = out / "data/vectors/legislator_year.parquet"
write_parquet(py[["bioguide_id", "year"]], p, {"vector": V})
log(out, "03_vectors", output=p.relative_to(out), rows=len(py), dropped_zero=int((~keep).sum()),
    inputs=["Data/[Vector]politician_year_notoken.csv"], dropped_columns=["vector_b"], size_mb=size_mb(p))

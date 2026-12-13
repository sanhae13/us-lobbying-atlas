"""Step 29: merge the 118th Congress build (2023-24) and the corrected 2017-22 legislator vectors into data/.

  python scripts/29_merge_118.py --out .

Inputs (git-ignored, rebuilt by scripts 20-28):
  source/118/build/                  2023-24 tables from scripts/25-27
  source/118/build/corrected_2017_22 legislator vectors with the congress-aware bill lookup (scripts/28)
  source/118/govinfo/BILLSUM-118-*.zip  CRS summaries for 118th bills that BILLSTATUS has none for
  source/118/legislators/*.yaml      congress-legislators, for the 118th member list

Replaces in data/: vectors/legislator_year.parquet, analysis/firm_legislator_cosine.parquet,
analysis/firm_year_connectedness.csv (2017-22 corrected + 2023-24).
Appends 2023-24 / 118th rows to every other table (rows from an earlier run of this script are
dropped first, so it can be re-run). Yearly and quarterly embeddings for 2023-24 are copied and
their rotations onto the 2022 space added to embeddings/alignment.npz.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from common import size_mb, write_parquet  # noqa: E402

from legmap import load  # noqa: E402

NEW_YEARS = (2023, 2024)
TERRITORIES = {"DC", "PR", "GU", "VI", "AS", "MP"}
TAG = re.compile(r"<[^>]+>")


def clean(text: str) -> str:  # scripts/15_bills_govinfo.clean
    t = TAG.sub(" ", html.unescape(text or ""))
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\s*\n\s*", "\n", t).strip()


def vec_table(path: Path):
    return load._with_vectors(path)


def merge_vectors(path: Path, old_keep, new_df, new_mat, cols):
    df, m = vec_table(path)
    keep = old_keep(df).to_numpy()
    out = pd.concat([df[keep][cols], new_df[cols]], ignore_index=True)
    write_parquet(out, path, {"vector": np.vstack([m[keep], new_mat]).astype(np.float32)})
    return len(out)


def billsum(govinfo: Path) -> dict:
    """bill_id -> cleaned CRS summary (introduced version first, else earliest)."""
    out = {}
    for z in sorted(govinfo.glob("BILLSUM-118-*.zip")):
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                x = zf.read(n).decode("utf-8", "replace")
                it = re.search(r'<item congress="(\d+)" measure-type="([a-z]+)" measure-number="(\d+)"', x)
                if not it:
                    continue
                sums = re.findall(r'<summary summary-id="[^"]*?v(\d+)".*?<action-date>([\d-]*)</action-date>'
                                  r'.*?<summary-text><!\[CDATA\[(.*?)\]\]></summary-text>', x, re.S)
                if sums:
                    sums.sort(key=lambda s: (s[0] != "00", s[1]))
                    out[f"{it.group(2)}{int(it.group(3))}-{it.group(1)}"] = clean(sums[0][2])
    return out


def members_118(src: Path, sponsors: pd.DataFrame) -> pd.DataFrame:
    """118th Congress members (terms overlapping 2023-01-03..2025-01-03), paper-style rows."""
    import yaml
    rows = []
    for k in ("historical", "current"):
        for p in yaml.safe_load((src / f"legislators-{k}.yaml").read_text(encoding="utf-8")):
            bg = p["id"].get("bioguide")
            for t in p.get("terms", []):
                if t["start"] < "2025-01-03" and t["end"] > "2023-01-03":
                    rows.append(dict(bioguide_id=bg, last_name=p["name"]["last"], first=p["name"].get("first", ""),
                                     party=(t.get("party") or "")[:1], state=t["state"], district=t.get("district"),
                                     chamber={"rep": "house", "sen": "senate"}[t["type"]]))
    m = pd.DataFrame(rows).drop_duplicates("bioguide_id", keep="last")
    full = sponsors.set_index("bioguide_id").name
    title = m.chamber.map({"house": "Rep.", "senate": "Sen."})
    tail = np.where(m.chamber == "house", "-" + m.district.astype("Int64").astype(str).str.replace("<NA>", ""), "")
    made = title + " " + m.last_name + ", " + m.first + " [" + m.party + "-" + m.state + tail + "]"
    m["name"] = m.bioguide_id.map(full).fillna(made)
    m["congress"] = 118
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = a.out / "data"
    b = ROOT / "source/118/build"
    c = b / "corrected_2017_22"
    info: dict = {"step": "29_merge_118", "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    new = lambda df: df.year.isin(NEW_YEARS)  # noqa: E731

    # ---- embeddings + rotations
    for p in sorted((b / "embeddings").glob("w2v_bill_*.parquet")):
        shutil.copy2(p, d / "embeddings" / p.name)
    for p in sorted((b / "embeddings/quarterly").glob("w2v_bill_*.parquet")):
        shutil.copy2(p, d / "embeddings/quarterly" / p.name)
    rot = dict(np.load(d / "embeddings/alignment.npz"))
    rot.update(dict(np.load(b / "embeddings/alignment_118.npz")))
    np.savez_compressed(d / "embeddings/alignment.npz", **rot)
    info["rotations"] = len(rot)

    # ---- vectors
    lv_c, LV_c = vec_table(c / "legislator_year_corrected.parquet")
    lv_n, LV_n = vec_table(b / "vectors/legislator_year_118.parquet")
    lv = pd.concat([lv_c, lv_n], ignore_index=True)[["bioguide_id", "year", "n_bills", "n_tokens"]]
    write_parquet(lv, d / "vectors/legislator_year.parquet", {"vector": np.vstack([LV_c, LV_n])})
    fy_n, FY_n = vec_table(b / "vectors/firm_year_118.parquet")
    info["firm_year"] = merge_vectors(d / "vectors/firm_year.parquet", lambda x: ~new(x), fy_n, FY_n,
                                      ["firm_id", "year", "n_tokens"])
    bv_n, BV_n = vec_table(b / "vectors/bill_118.parquet")
    info["bill_vectors"] = merge_vectors(d / "vectors/bill.parquet", lambda x: ~new(x), bv_n, BV_n,
                                         ["bill_id", "year", "n_tokens"])
    info["legislator_year"] = len(lv)

    # ---- analysis (2017-22 corrected + 2023-24)
    cos = pd.concat([pd.read_parquet(c / "firm_legislator_cosine_corrected.parquet"),
                     pd.read_parquet(b / "analysis/firm_legislator_cosine_118.parquet")], ignore_index=True)
    cos = cos[["firm_id", "bioguide_id", "year", "n_bills", "cos_sim"]]
    write_parquet(cos, d / "analysis/firm_legislator_cosine.parquet")
    conn = pd.concat([pd.read_csv(c / "firm_year_connectedness_corrected.csv"),
                      pd.read_parquet(b / "analysis/firm_year_connectedness_118.parquet")], ignore_index=True)
    conn.round(5).to_csv(d / "analysis/firm_year_connectedness.csv", index=False)

    # ---- meta
    bills = pd.read_parquet(d / "meta/bills.parquet")
    b118 = pd.read_parquet(b / "meta/bills_118.parquet")
    bs = billsum(ROOT / "source/118/govinfo")
    miss = b118.summary.isna()
    b118.loc[miss, "summary"] = b118.loc[miss, "bill_id"].map(bs)
    info["bills_118"] = dict(rows=len(b118), summary_from_billstatus=int((~miss).sum()),
                             summary_from_billsum=int(b118.summary.notna().sum() - (~miss).sum()))
    pd.concat([bills[bills.congress != 118], b118], ignore_index=True).to_parquet(d / "meta/bills.parquet", index=False)
    sp_old = pd.read_csv(d / "meta/sponsors_govinfo.csv")
    sp_new = pd.read_csv(b / "meta/sponsors_govinfo_118.csv")
    pd.concat([sp_old[~sp_old.bioguide_id.isin(sp_new.bioguide_id)], sp_new]).sort_values("bioguide_id").to_csv(
        d / "meta/sponsors_govinfo.csv", index=False)
    leg = pd.read_csv(d / "meta/legislators.csv")
    m118 = members_118(ROOT / "source/118/legislators", sp_new)
    deleg = m118[m118.state.isin(TERRITORIES)]
    voting = m118[~m118.state.isin(TERRITORIES)]
    pd.concat([leg[leg.congress != 118], voting[leg.columns]], ignore_index=True).to_csv(d / "meta/legislators.csv", index=False)
    oth = pd.read_csv(d / "meta/legislators_other.csv")
    add = deleg[~deleg.bioguide_id.isin(oth.bioguide_id)][oth.columns]
    pd.concat([oth, add]).sort_values("bioguide_id").to_csv(d / "meta/legislators_other.csv", index=False)
    info["legislators_118"] = dict(voting=len(voting), delegates=len(deleg), delegates_added_to_other=len(add))

    # ---- graph edges
    g = d / "graph"
    for name, key in [("edges_legislator_bill", "congress"), ("edges_legislator_bill_cosponsor", "congress")]:
        o = pd.read_csv(g / f"{name}.csv")
        n = pd.read_csv(b / f"graph/{name}_118.csv")
        pd.concat([o[o[key] != 118], n[o.columns]], ignore_index=True).to_csv(g / f"{name}.csv", index=False)
    for name in ("edges_firm_bill", "edges_firm_legislator"):
        o = pd.read_csv(g / f"{name}.csv")
        n = pd.read_csv(b / f"graph/{name}_118.csv")
        pd.concat([o[~new(o)], n[o.columns]], ignore_index=True).to_csv(g / f"{name}.csv", index=False)

    # ---- LDA tables and lobbying text
    f_o, f_n = pd.read_parquet(d / "lda/filings.parquet"), pd.read_parquet(b / "lda/filings_118.parquet")
    old_ids = set(f_o.filing_uuid[~new(f_o)])
    pd.concat([f_o[~new(f_o)], f_n], ignore_index=True).to_parquet(d / "lda/filings.parquet", index=False)
    a_o, a_n = pd.read_parquet(d / "lda/activities.parquet"), pd.read_parquet(b / "lda/activities_118.parquet")
    pd.concat([a_o[a_o.filing_uuid.isin(old_ids)], a_n], ignore_index=True).to_parquet(d / "lda/activities.parquet", index=False)
    ff_o, ff_n = pd.read_csv(d / "lda/filing_firm.csv"), pd.read_csv(b / "lda/filing_firm_118.csv")
    pd.concat([ff_o[ff_o.filing_uuid.isin(old_ids)], ff_n[["filing_uuid", "firm_id"]]]).to_csv(d / "lda/filing_firm.csv", index=False)
    ab_o, ab_n = pd.read_csv(d / "lda/activity_bills.csv"), pd.read_csv(b / "lda/activity_bills_118.csv")
    pd.concat([ab_o[ab_o.filing_uuid.isin(old_ids)], ab_n]).to_csv(d / "lda/activity_bills.csv", index=False)
    # client records first seen in 2023-24 (matched to an existing firm by exact normalised name)
    from legmap.lda import norm_name
    cf = pd.read_csv(d / "lda/client_firm.csv")
    cf = cf[cf.rule != "2023-24 filing, same name"]
    x = f_n.merge(ff_n, on="filing_uuid")
    x = x[~x.client_id.isin(cf.client_id)]
    nc = x.groupby(["client_id", "client_name", "firm_id"]).size().rename("n_filings").reset_index()
    nc["norm"] = nc.client_name.map(norm_name)
    nc["rule"] = "2023-24 filing, same name"
    pd.concat([cf, nc[cf.columns]], ignore_index=True).to_csv(d / "lda/client_firm.csv", index=False)
    firms = pd.read_csv(d / "meta/firms.csv")
    per = f_n.merge(ff_n, on="filing_uuid").groupby("firm_id").agg(last=("year", "max"))
    base_n = firms.firm_id.map(pd.read_csv(d / "lda/filing_firm.csv").merge(
        pd.read_parquet(d / "lda/filings.parquet", columns=["filing_uuid", "year"]), on="filing_uuid")
        .groupby("firm_id").size())
    firms["n_filings"] = base_n.fillna(firms.n_filings).astype(int)
    firms["last_year"] = np.maximum(firms.last_year, firms.firm_id.map(per["last"]).fillna(0).astype(int))
    firms["n_client_records"] = firms.firm_id.map(
        pd.read_csv(d / "lda/client_firm.csv").groupby("firm_id").client_id.nunique()).fillna(firms.n_client_records).astype(int)
    firms.to_csv(d / "meta/firms.csv", index=False)
    li_o, li_n = pd.read_parquet(d / "text/lobbying_issues.parquet"), pd.read_parquet(b / "text/lobbying_issues_118.parquet")
    pd.concat([li_o[~new(li_o)], li_n], ignore_index=True).to_parquet(d / "text/lobbying_issues.parquet", index=False)
    info["client_records_added"] = len(nc)
    info["firms_with_2023_24_filings"] = int(per.shape[0])

    info["sizes_mb"] = {str(p.relative_to(a.out).as_posix()): size_mb(p) for p in sorted(d.rglob("*")) if p.is_file()
                        and size_mb(p) > 5}
    with open(a.out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info, default=str) + "\n")
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()

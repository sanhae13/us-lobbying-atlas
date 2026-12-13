"""Count what was collected and match 2023-24 LDA clients to existing firms and SEC NYSE/Nasdaq companies.

  python scripts/22_match_firms_118.py --root <project root>

Reads source/118/* and the existing tables (data/lda/client_firm.csv, data/meta/firms.csv,
raw/audit/firm_crosswalk.csv). Writes source/118/match/*.csv and prints a JSON summary.
Matching is exact on legmap.lda.norm_name (the rule-2 normalisation used for the 2017-22 firms);
fuzzier rules are left for the build step.
"""
import argparse
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    a = p.parse_args()
    root = Path(a.root)
    sys.path.insert(0, str(root / "src"))
    from legmap.lda import norm_name

    base = root / "source" / "118"
    out = base / "match"
    out.mkdir(exist_ok=True)
    S = {}

    # ---- LDA
    rows = []
    for y in (2023, 2024):
        f = base / "lda" / f"filings_{y}.jsonl"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                c = r.get("client") or {}
                rows.append((r["filing_uuid"], r["filing_year"], r["filing_type"], c.get("id"), c.get("name") or "",
                             (r.get("registrant") or {}).get("id"), bool(r.get("lobbying_activities"))))
    lda = pd.DataFrame(rows, columns=["filing_uuid", "year", "type", "client_id", "client_name", "registrant_id", "has_activity"])
    lda = lda.drop_duplicates("filing_uuid")
    totals = json.loads((base / "lda" / "totals.json").read_text()) if (base / "lda" / "totals.json").exists() else {}
    S["lda_filings"] = {str(y): {"saved": int((lda.year == y).sum()), "api_count": totals.get(str(y), {}).get("count")} for y in (2023, 2024)}
    lda["norm"] = lda.client_name.map(norm_name)

    # ---- (a) existing firms
    cf = pd.read_csv(root / "data" / "lda" / "client_firm.csv")
    firms = pd.read_csv(root / "data" / "meta" / "firms.csv")
    by_id = dict(zip(cf.client_id, cf.firm_id))
    by_norm = dict(zip(firms.norm, firms.firm_id))
    by_norm.update({n: f for n, f in zip(cf.norm, cf.firm_id) if n not in by_norm})
    lda["firm_id"] = lda.client_id.map(by_id)
    lda["firm_how"] = lda.firm_id.notna().map({True: "client_id", False: None})
    m = lda.firm_id.isna()
    lda.loc[m, "firm_id"] = lda.loc[m, "norm"].map(by_norm)
    lda.loc[m & lda.firm_id.notna(), "firm_how"] = "norm_name"
    hit = lda[lda.firm_id.notna()]
    hit[["filing_uuid", "year", "client_id", "client_name", "firm_id", "firm_how"]].to_csv(out / "existing_firm_filings.csv", index=False)
    cw = pd.read_csv(root / "raw" / "audit" / "firm_crosswalk.csv")
    lob_firms = set(cw.lob_id)
    S["existing_firms"] = {
        "our_firm_ids_total": int(firms.firm_id.nunique()),
        "with_filings_any": int(hit.firm_id.nunique()),
        "with_filings_2023": int(hit[hit.year == 2023].firm_id.nunique()),
        "with_filings_2024": int(hit[hit.year == 2024].firm_id.nunique()),
        "filings_matched": int(len(hit)),
        "matched_by": hit.firm_how.value_counts().to_dict(),
        "lobbyview_941_total": len(lob_firms),
        "lobbyview_firms_with_filings": int(cw[cw.firm_id.isin(set(hit.firm_id))].lob_id.nunique()),
    }

    # ---- (b) new candidates: SEC NYSE/Nasdaq companies that are LDA clients
    secf = base / "sec" / "company_tickers_exchange.json"
    if secf.exists():
        j = json.loads(secf.read_text(encoding="utf-8"))
        sec = pd.DataFrame(j["data"], columns=j["fields"])
        S["sec"] = {"rows": len(sec), "by_exchange": sec.exchange.value_counts(dropna=False).to_dict()}
        sec = sec[sec.exchange.isin(["NYSE", "Nasdaq"])].copy()
        sec["norm"] = sec.name.map(norm_name)
        sec = sec[sec.norm.str.len() >= 3]
        cos = sec.drop_duplicates("cik")
        S["sec"]["nyse_nasdaq_companies"] = int(cos.cik.nunique())
        sec_norm = cos.groupby("norm").agg(cik=("cik", "first"), sec_name=("name", "first"), ticker=("ticker", "first"),
                                           exchange=("exchange", "first")).reset_index()
        cl = lda.groupby("norm").agg(n_filings=("filing_uuid", "size"), client_names=("client_name", lambda s: " | ".join(sorted(set(s))[:5])),
                                     years=("year", lambda s: ",".join(map(str, sorted(set(s))))),
                                     existing_firm=("firm_id", "first")).reset_index()
        mm = cl.merge(sec_norm, on="norm")
        mm.to_csv(out / "sec_lda_name_matches.csv", index=False)
        new = mm[mm.existing_firm.isna()]
        new.to_csv(out / "new_candidates.csv", index=False)
        S["sec_match"] = {"sec_companies_matched_to_lda_clients": int(mm.cik.nunique()),
                          "of_which_existing_firms": int(mm.existing_firm.notna().sum()),
                          "new_candidate_companies": int(new.cik.nunique()),
                          "new_candidate_filings": int(new.n_filings.sum())}

    # ---- bills: introduced versions in BILLS zips
    pat = re.compile(r"BILLS-(\d+)([a-z]+?)(\d+)(ih|is)\.xml$")
    bills = Counter()
    gov = base / "govinfo"
    for z in sorted(gov.glob("BILLS-*.zip")):
        cong, sess = z.stem.split("-")[1:3]
        year = {("118", "1"): 2023, ("118", "2"): 2024, ("117", "2"): 2022}.get((cong, sess))
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                mt = pat.search(n)
                if mt:
                    bills[(year, mt.group(2))] += 1
    S["bills_introduced"] = {f"{y}": {t: n for (yy, t), n in sorted(bills.items()) if yy == y} for y in (2022, 2023, 2024)}
    for coll in ("BILLSTATUS", "BILLSUM"):
        c = Counter()
        for z in gov.glob(f"{coll}-118-*.zip"):
            with zipfile.ZipFile(z) as zf:
                c[z.stem.split("-")[-1]] = sum(n.endswith(".xml") for n in zf.namelist())
        S[coll.lower() + "_118_xml"] = dict(sorted(c.items()))

    # ---- legislators serving in the 118th (2023-01-03 .. 2025-01-03)
    leg = base / "legislators"
    if (leg / "legislators-current.csv").exists():
        cur = pd.read_csv(leg / "legislators-current.csv")
        his = pd.read_csv(leg / "legislators-historical.csv", low_memory=False)
        S["legislators"] = {"current": len(cur), "historical": len(his)}

    # ---- sizes
    sz = {}
    for d in ("lda", "govinfo", "sec", "legislators"):
        fs = [f for f in (base / d).rglob("*") if f.is_file()] if (base / d).exists() else []
        sz[d] = {"files": len(fs), "MB": round(sum(f.stat().st_size for f in fs) / 1e6, 1)}
    S["sizes"] = sz
    (out / "summary.json").write_text(json.dumps(S, indent=2, default=str))
    print(json.dumps(S, indent=2, default=str))


if __name__ == "__main__":
    main()

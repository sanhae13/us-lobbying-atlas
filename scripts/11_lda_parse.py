"""Step 11: flatten the LDA.gov filings downloaded by lda_fetch.py.

  python scripts/11_lda_parse.py --out .

Reads raw/lda/filings.jsonl (one LDA filing per line, gitignored) and writes
  data/lda/filings.parquet     one row per filing
  data/lda/activities.parquet  one row per lobbying activity (issue code + description)

Personal details in the filings (lobbyist names, contact names, phone numbers,
"posted by" names, addresses) are not copied. Source: LDA.gov REST API; the
Senate Office of Public Records cannot vouch for data or analyses derived from
these data after retrieval (see raw/lda/ACCESS.json for access dates).
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd


def money(x):
    return float(x) if x not in (None, "") else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    # issue-code list (LDA constants endpoint, public): data/meta/issue_codes.csv
    with urllib.request.urlopen("https://lda.gov/api/v1/constants/filing/lobbyingactivityissues/", timeout=60) as r:
        codes = json.load(r)
    pd.DataFrame([(c["value"], c["name"]) for c in codes], columns=["Code", "Description"]).to_csv(
        a.out / "data/meta/issue_codes.csv", index=False)
    raw = a.out / "raw" / "lda" / "filings.jsonl"
    filings, acts = [], []
    with open(raw, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            r, c = d["registrant"], d["client"]
            filings.append(dict(
                filing_uuid=d["filing_uuid"], year=d["filing_year"], filing_type=d["filing_type"],
                period=d["filing_period"], dt_posted=d["dt_posted"],
                registrant_id=r["id"], registrant_name=r["name"],
                client_id=c["id"], client_number=c["client_id"], client_name=c["name"],
                client_description=c.get("general_description") or "",
                client_state=c.get("state") or "", client_country=c.get("country") or "",
                client_self=bool(c.get("client_self_select")),
                income=money(d["income"]), expenses=money(d["expenses"]),
                n_activities=len(d["lobbying_activities"]),
                url=d["filing_document_url"]))
            for i, act in enumerate(d["lobbying_activities"], 1):
                acts.append(dict(
                    filing_uuid=d["filing_uuid"], ordinal=i, issue_code=act["general_issue_code"],
                    description=(act.get("description") or "").strip(),
                    n_lobbyists=len(act.get("lobbyists") or []),
                    entities="; ".join(e["name"] for e in act.get("government_entities") or [])))
    f = pd.DataFrame(filings).drop_duplicates("filing_uuid")
    f["amount"] = f.income.fillna(f.expenses)  # outside firms report income, self-filers expenses
    ac = pd.DataFrame(acts)
    ac = ac[ac.filing_uuid.isin(f.filing_uuid)]
    out = a.out / "data" / "lda"
    out.mkdir(parents=True, exist_ok=True)
    f.to_parquet(out / "filings.parquet", index=False)
    ac.to_parquet(out / "activities.parquet", index=False)
    info = dict(step="11_lda_parse", time=time.strftime("%Y-%m-%d %H:%M:%S"), filings=len(f),
                activities=len(ac), registrants=int(f.registrant_id.nunique()),
                lda_client_ids=int(f.client_id.nunique()),
                years=f.year.value_counts().sort_index().to_dict(),
                access=json.loads((raw.parent / "ACCESS.json").read_text(encoding="utf-8")),
                mb=round(sum(p.stat().st_size for p in out.iterdir()) / 2**20, 2))
    with open(a.out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info, default=str) + "\n")
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()

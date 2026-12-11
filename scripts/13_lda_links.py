"""Step 13: lobbying text and firm-bill links from the LDA.gov filings.

  python scripts/13_lda_links.py --out . [--src <original folder>]

Bill numbers are read from each activity description (legmap.lda.extract_bills)
and kept only if the bill exists in data/meta/bills.parquet (115th-117th Congress).

Writes
  data/lda/activity_bills.csv          filing_uuid, ordinal, bill_id (one row per mention)
  data/text/lobbying_issues.parquet firm_id, year, issue_code, issue_text, n_reports, bill_ids
                                        (same text de-duplicated per firm-year-issue code)
  data/graph/edges_firm_bill.csv   firm_id, bill_id, year, n_mentions, issue_codes
With --src, a private comparison with LobbyView's bill ids for the same
activities is written to raw/audit/bill_links_vs_lobbyview.json (never committed).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from legmap import load  # noqa: E402
from legmap.lda import congress_of, extract_bills, resolve_congress  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path)
    a = ap.parse_args()
    d = a.out / "data"
    f = pd.read_parquet(d / "lda/filings.parquet")
    ac = pd.read_parquet(d / "lda/activities.parquet")
    ff = pd.read_csv(d / "lda/filing_firm.csv")
    ac = ac.merge(f[["filing_uuid", "year"]], on="filing_uuid").merge(ff, on="filing_uuid")
    bt = load.bills()
    known = dict(zip(bt.bill_id, bt.title.fillna("").str.lower()))

    ac["found"] = [extract_bills(t, y) for t, y in zip(ac.description, ac.year)]
    ac["bills"] = [list(dict.fromkeys(r for b in bs if (r := resolve_congress(b, t, known))))
                   for bs, t in zip(ac.found, ac.description)]
    ac["moved"] = [sum(not r.endswith(f"-{congress_of(y)}") for r in rs) for rs, y in zip(ac.bills, ac.year)]

    ac["issue_text"] = ac.description.str.strip()
    t = ac[ac.issue_text != ""]
    li = (t.groupby(["firm_id", "year", "issue_code", "issue_text"], as_index=False)
          .agg(n_reports=("filing_uuid", "nunique"),
               bill_ids=("bills", lambda s: ",".join(sorted({b for x in s for b in x})))))
    (d / "text").mkdir(exist_ok=True)
    li.to_parquet(d / "text/lobbying_issues.parquet", index=False)

    e = ac[["firm_id", "year", "issue_code", "bills"]].explode("bills").dropna()
    e = (e.groupby(["firm_id", "bills", "year"])
         .agg(n_mentions=("issue_code", "size"), issue_codes=("issue_code", lambda s: ",".join(sorted(set(s)))))
         .reset_index().rename(columns={"bills": "bill_id"}))
    e.to_csv(d / "graph/edges_firm_bill.csv", index=False)

    n_found = int(ac.found.map(len).sum())
    info = dict(step="13_lda_links", time=time.strftime("%Y-%m-%d %H:%M:%S"),
                activities=len(ac), with_text=int((ac.issue_text != "").sum()),
                bill_numbers_found=n_found, kept_in_bill_list=int(ac.bills.map(len).sum()),
                moved_to_previous_congress=int(ac.moved.sum()),
                activities_with_bill=int(ac.bills.map(bool).sum()), lobbying_texts=len(li),
                firm_bill_edges=len(e), firms_with_bill=int(e.firm_id.nunique()), bills_lobbied=int(e.bill_id.nunique()))
    if a.src:
        lv = pd.read_csv(a.src / "Data/lobbyview/text.csv",
                         usecols=["report_uuid", "general_issue_code", "issue_text", "bill_id_agg"])
        lv["lv"] = lv.bill_id_agg.fillna("").str.strip("{}").map(lambda s: {b for b in s.split(",") if b})
        key = lambda s: s.fillna("").str.replace(r"\s+", " ", regex=True).str.strip().str[:200]  # noqa: E731
        lv["k"] = key(lv.issue_text)
        lv = lv.groupby(["report_uuid", "general_issue_code", "k"]).lv.agg(lambda v: set().union(*v)).reset_index()
        ac["k"] = key(ac.description)
        x = ac.merge(lv, left_on=["filing_uuid", "issue_code", "k"],
                     right_on=["report_uuid", "general_issue_code", "k"], how="left")
        x["lv"] = x.lv.map(lambda v: v if isinstance(v, set) else set())
        x["ours"] = x.bills.map(set)
        both = sum(len(o & v) for o, v in zip(x.ours, x.lv))
        ours, theirs = int(x.ours.map(len).sum()), int(x.lv.map(len).sum())
        only_lv = [(t, sorted(v - o)) for t, o, v in zip(x.description, x.ours, x.lv) if v - o]
        only_us = [(t, sorted(o - v)) for t, o, v in zip(x.description, x.ours, x.lv) if o - v]
        audit = dict(activities_matched=int(x.report_uuid.notna().sum()), ours=ours, lobbyview=theirs,
                     both=both, precision_vs_lv=round(both / max(ours, 1), 3), recall_vs_lv=round(both / max(theirs, 1), 3),
                     sample_only_lobbyview=[(s[:300], b) for s, b in only_lv[:40]],
                     sample_only_ours=[(s[:300], b) for s, b in only_us[:40]])
        out = a.out / "raw/audit"
        out.mkdir(parents=True, exist_ok=True)
        (out / "bill_links_vs_lobbyview.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
        info["audit_vs_lobbyview"] = {k: v for k, v in audit.items() if not k.startswith("sample")}
    with open(a.out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

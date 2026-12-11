"""Step 15: bill metadata from govinfo BILLSTATUS bulk data (public domain).

  python scripts/15_bills_govinfo.py --out .

Reads raw/govinfo/BILLSTATUS-{115,116,117}-{type}.zip, downloaded from
https://www.govinfo.gov/bulkdata/BILLSTATUS (gitignored; access date in
raw/govinfo/ACCESS.txt), and rewrites with the same columns as before
  data/meta/bills.parquet             bill_id, congress, bill_type, bill_number, introduced_date,
                                      status (latest action), sponsor_bioguide_id, title,
                                      policy_area, summary (CRS summary of the introduced version,
                                      or the earliest one available, HTML removed)
  data/graph/edges_legislator_bill.csv bioguide_id, bill_id, congress
  data/graph/edges_legislator_bill_cosponsor.csv bioguide_id, bill_id, congress, date (withdrawn ones dropped)
  data/meta/sponsors_govinfo.csv      bioguide_id, name, party, state (as written in BILLSTATUS)
This replaces the LobbyView bill table (ids, dates, sponsors, summaries) and the
older Congress.gov title list; policy areas and titles come from the same records.
"""
import argparse
import html
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

TYPES = ["hr", "s", "hres", "sres", "hjres", "sjres", "hconres", "sconres"]
TAG = re.compile(r"<[^>]+>")


def clean(text: str) -> str:
    t = TAG.sub(" ", html.unescape(text or ""))
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\s*\n\s*", "\n", t).strip()


def parse(xml: bytes) -> tuple[dict, dict | None, list[dict]]:
    b = ET.fromstring(xml).find("bill")
    btype = (b.findtext("type") or b.findtext("billType") or "").lower()
    number = int(b.findtext("number") or b.findtext("billNumber"))
    congress = int(b.findtext("congress"))
    sums = b.findall("summaries/summary") or b.findall("summaries/billSummaries/item")
    sums = sorted(sums, key=lambda s: (s.findtext("versionCode") != "00", s.findtext("actionDate") or ""))
    sp = b.find("sponsors/item")
    row = dict(bill_id=f"{btype}{number}-{congress}", congress=congress, bill_type=btype, bill_number=number,
               introduced_date=b.findtext("introducedDate"), status=b.findtext("latestAction/text"),
               sponsor_bioguide_id=sp.findtext("bioguideId") if sp is not None else None,
               title=b.findtext("title"), policy_area=b.findtext("policyArea/name"),
               summary=clean(sums[0].findtext("text")) if sums else None)
    cos = [dict(bioguide_id=c.findtext("bioguideId"), bill_id=row["bill_id"], congress=congress,
                date=c.findtext("sponsorshipDate"), withdrawn=c.findtext("sponsorshipWithdrawnDate"))
           for c in b.findall("cosponsors/item")]
    who = None
    if sp is not None:
        who = dict(bioguide_id=sp.findtext("bioguideId"), name=sp.findtext("fullName"),
                   party=sp.findtext("party"), state=sp.findtext("state"))
    return row, who, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    raw = a.out / "raw/govinfo"
    rows, who, cosp = [], {}, []
    for c in (115, 116, 117):
        for t in TYPES:
            with zipfile.ZipFile(raw / f"BILLSTATUS-{c}-{t}.zip") as z:
                for n in z.namelist():
                    if n.endswith(".xml"):
                        r, w, cs = parse(z.read(n))
                        rows.append(r)
                        cosp += cs
                        if w and w["bioguide_id"]:
                            who[w["bioguide_id"]] = w
    bills = pd.DataFrame(rows).drop_duplicates("bill_id").sort_values(["congress", "bill_type", "bill_number"])
    bills["policy_area"] = bills.policy_area.str.lower()  # same casing as the earlier table
    prev = a.out / "raw/audit/lobbyview_before/bills.parquet"
    old = pd.read_parquet(prev if prev.exists() else a.out / "data/meta/bills.parquet", columns=["bill_id"])
    bills.to_parquet(a.out / "data/meta/bills.parquet", index=False)
    e = bills[["sponsor_bioguide_id", "bill_id", "congress"]].dropna().rename(columns={"sponsor_bioguide_id": "bioguide_id"})
    e.to_csv(a.out / "data/graph/edges_legislator_bill.csv", index=False)
    c = pd.DataFrame(cosp)
    c = c[c.withdrawn.isna()].drop(columns="withdrawn")
    c.to_csv(a.out / "data/graph/edges_legislator_bill_cosponsor.csv", index=False)
    pd.DataFrame(who.values()).sort_values("bioguide_id").to_csv(a.out / "data/meta/sponsors_govinfo.csv", index=False)
    info = dict(step="15_bills_govinfo", time=time.strftime("%Y-%m-%d %H:%M:%S"),
                access=(raw / "ACCESS.txt").read_text().strip() if (raw / "ACCESS.txt").exists() else None,
                bills=len(bills), with_title=int(bills.title.notna().sum()),
                with_summary=int(bills.summary.notna().sum()), with_policy_area=int(bills.policy_area.notna().sum()),
                with_sponsor=int(bills.sponsor_bioguide_id.notna().sum()), sponsors=len(who),
                cosponsorships=len(c),
                in_previous_table=int(bills.bill_id.isin(old.bill_id).sum()), previous_table=len(old))
    with open(a.out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

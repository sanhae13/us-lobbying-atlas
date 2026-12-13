"""118th Congress (2023-24) step 3: lobbying text, bill references, sponsorship, firm-legislator edges.

  python scripts/25_link_118.py

Reuses the public pipeline's code so the rules are identical to 2017-22:
  * LDA filing/activity fields      = scripts/11_lda_parse.py
  * firm ids                         = existing 1,156 firm_ids only (source/118/match/existing_firm_filings.csv)
  * bill numbers in issue text       = legmap.lda.extract_bills + resolve_congress  (scripts/13)
  * lobbying_issues / firm-bill edges = scripts/13 groupings
  * sponsor / cosponsor (separate)   = scripts/15 parse() on BILLSTATUS-118 (all 8 bill types)
  * firm-legislator edges            = scripts/16: firm lobbied bill B in year y and legislator
                                       sponsored OR cosponsored B; n_bills = distinct linking bills
Every bill id carries its Congress ("hr1234-118").
Outputs only under source/118/build/.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from legmap.lda import congress_of, extract_bills, resolve_congress  # noqa: E402

S118 = ROOT / "source/118"
OUT = S118 / "build"
TYPES = ["hr", "s", "hres", "sres", "hjres", "sjres", "hconres", "sconres"]


def _script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").lstrip("0123456789_"),
                                                  ROOT / "scripts" / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def money(x):
    return float(x) if x not in (None, "") else None


def parse_lda(paths, keep: set | None):
    """Same fields as scripts/11_lda_parse.py; keep = filing_uuids to keep (None = all)."""
    filings, acts = [], []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                if keep is not None and d["filing_uuid"] not in keep:
                    continue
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
    f["amount"] = f.income.fillna(f.expenses)
    ac = pd.DataFrame(acts)
    ac = ac[ac.filing_uuid.isin(f.filing_uuid)]
    return f, ac


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lda").mkdir(exist_ok=True)
    (OUT / "graph").mkdir(exist_ok=True)
    (OUT / "meta").mkdir(exist_ok=True)
    (OUT / "text").mkdir(exist_ok=True)
    info: dict = {"step": "25_link_118", "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ---- (c) bills, sponsors, cosponsors from BILLSTATUS-118 (scripts/15 parse)
    s15 = _script("15_bills_govinfo.py")
    rows, who, cosp = [], {}, []
    for t in TYPES:
        with zipfile.ZipFile(S118 / f"govinfo/BILLSTATUS-118-{t}.zip") as z:
            for n in z.namelist():
                if n.endswith(".xml"):
                    r, w, cs = s15.parse(z.read(n))
                    rows.append(r)
                    cosp += cs
                    if w and w["bioguide_id"]:
                        who[w["bioguide_id"]] = w
    bills = pd.DataFrame(rows).drop_duplicates("bill_id").sort_values(["congress", "bill_type", "bill_number"])
    bills["policy_area"] = bills.policy_area.str.lower()
    bills.to_parquet(OUT / "meta/bills_118.parquet", index=False)
    sp = bills[["sponsor_bioguide_id", "bill_id", "congress"]].dropna().rename(
        columns={"sponsor_bioguide_id": "bioguide_id"})
    sp.to_csv(OUT / "graph/edges_legislator_bill_118.csv", index=False)
    co_all = pd.DataFrame(cosp)
    co = co_all[co_all.withdrawn.isna()].drop(columns="withdrawn")
    co.to_csv(OUT / "graph/edges_legislator_bill_cosponsor_118.csv", index=False)
    pd.DataFrame(who.values()).sort_values("bioguide_id").to_csv(OUT / "meta/sponsors_govinfo_118.csv", index=False)
    info["bills"] = dict(bills=len(bills), by_type=bills.bill_type.value_counts().to_dict(),
                         with_sponsor=int(bills.sponsor_bioguide_id.notna().sum()),
                         sponsor_edges=len(sp), cosponsor_edges=len(co),
                         cosponsor_withdrawn_dropped=int(co_all.withdrawn.notna().sum()),
                         sponsors=sp.bioguide_id.nunique(), cosponsors=co.bioguide_id.nunique(),
                         legislators_any=len(set(sp.bioguide_id) | set(co.bioguide_id)))

    # ---- (a) LDA filings/activities 2023-24, existing firms only
    ef = pd.read_csv(S118 / "match/existing_firm_filings.csv")
    f, ac = parse_lda([S118 / "lda/filings_2023.jsonl", S118 / "lda/filings_2024.jsonl"], set(ef.filing_uuid))
    f.to_parquet(OUT / "lda/filings_118.parquet", index=False)
    ac.to_parquet(OUT / "lda/activities_118.parquet", index=False)
    ff = ef[["filing_uuid", "firm_id", "firm_how"]]
    ff.to_csv(OUT / "lda/filing_firm_118.csv", index=False)  # pre-matching table: how each filing was matched
    info["lda"] = dict(filings=len(f), activities=len(ac), by_year=f.year.value_counts().sort_index().to_dict(),
                       firms=int(ff.firm_id.nunique()), matched_how=ff.firm_how.value_counts().to_dict(),
                       firms_by_year=f.merge(ff, on="filing_uuid").groupby("year").firm_id.nunique().to_dict())

    # ---- (b) bill references (scripts/13 rules); known bills = 117th (data/meta) + 118th
    old = pd.read_parquet(ROOT / "data/meta/bills.parquet", columns=["bill_id", "title"])
    bt = pd.concat([old, bills[["bill_id", "title"]]])
    known = dict(zip(bt.bill_id, bt.title.fillna("").str.lower()))
    ac = ac.merge(f[["filing_uuid", "year"]], on="filing_uuid").merge(ff[["filing_uuid", "firm_id"]], on="filing_uuid")
    ac["found"] = [extract_bills(t, y) for t, y in zip(ac.description, ac.year)]
    ac["bills"] = [list(dict.fromkeys(r for b in bs if (r := resolve_congress(b, t, known))))
                   for bs, t in zip(ac.found, ac.description)]
    ac["moved"] = [sum(not r.endswith(f"-{congress_of(y)}") for r in rs) for rs, y in zip(ac.bills, ac.year)]
    # pre-matching (every regex hit) and post-matching (kept, congress resolved) tables
    raw = ac[["filing_uuid", "ordinal", "year", "found"]].explode("found").dropna().rename(columns={"found": "bill_id_regex"})
    raw.to_csv(OUT / "lda/activity_bills_regex_118.csv", index=False)
    kept = ac[["filing_uuid", "ordinal", "bills"]].explode("bills").dropna().rename(columns={"bills": "bill_id"})
    kept.to_csv(OUT / "lda/activity_bills_118.csv", index=False)

    ac["issue_text"] = ac.description.str.strip()
    t = ac[ac.issue_text != ""]
    li = (t.groupby(["firm_id", "year", "issue_code", "issue_text"], as_index=False)
          .agg(n_reports=("filing_uuid", "nunique"),
               bill_ids=("bills", lambda s: ",".join(sorted({b for x in s for b in x})))))
    li.to_parquet(OUT / "text/lobbying_issues_118.parquet", index=False)
    e = ac[["firm_id", "year", "issue_code", "bills"]].explode("bills").dropna()
    e = (e.groupby(["firm_id", "bills", "year"])
         .agg(n_mentions=("issue_code", "size"), issue_codes=("issue_code", lambda s: ",".join(sorted(set(s)))))
         .reset_index().rename(columns={"bills": "bill_id"}))
    e["congress"] = e.bill_id.str.rsplit("-", n=1).str[1].astype(int)
    e.to_csv(OUT / "graph/edges_firm_bill_118.csv", index=False)
    info["bill_refs"] = dict(
        activities=len(ac), with_text=int((ac.issue_text != "").sum()),
        bill_numbers_found=int(ac.found.map(len).sum()), kept_in_bill_list=int(ac.bills.map(len).sum()),
        moved_to_previous_congress=int(ac.moved.sum()), activities_with_bill=int(ac.bills.map(bool).sum()),
        lobbying_texts=len(li), firm_bill_edges=len(e),
        firm_bill_edges_by_year=e.groupby("year").size().to_dict(),
        firm_bill_edges_by_congress=e.groupby("congress").size().to_dict(),
        firms_with_bill_by_year=e.groupby("year").firm_id.nunique().to_dict(),
        bills_lobbied_by_year=e.groupby("year").bill_id.nunique().to_dict())

    # ---- (d) firm-legislator edges (scripts/16 definition). 117th bills named in 2023-24
    # reports join with the existing 117th sponsor tables.
    sp_old = pd.read_csv(ROOT / "data/graph/edges_legislator_bill.csv")
    co_old = pd.read_csv(ROOT / "data/graph/edges_legislator_bill_cosponsor.csv")
    spall = pd.concat([sp[["bioguide_id", "bill_id"]], co[["bioguide_id", "bill_id"]],
                       sp_old[["bioguide_id", "bill_id"]], co_old[["bioguide_id", "bill_id"]]]).drop_duplicates()
    fl = (e.merge(spall, on="bill_id").groupby(["firm_id", "bioguide_id", "year"]).bill_id.nunique()
          .rename("n_bills").reset_index())
    fl.to_csv(OUT / "graph/edges_firm_legislator_118.csv", index=False)
    # sponsor-only count kept alongside for reference (not used by the existing definition)
    fls = (e.merge(pd.concat([sp, sp_old])[["bioguide_id", "bill_id"]].drop_duplicates(), on="bill_id")
           .groupby(["firm_id", "bioguide_id", "year"]).bill_id.nunique().rename("n_bills_sponsor_only").reset_index())
    fls.to_csv(OUT / "graph/edges_firm_legislator_sponsor_only_118.csv", index=False)
    info["firm_legislator"] = dict(
        edges=len(fl), by_year=fl.groupby("year").size().to_dict(),
        firms_by_year=fl.groupby("year").firm_id.nunique().to_dict(),
        legislators_by_year=fl.groupby("year").bioguide_id.nunique().to_dict(),
        sponsor_only_edges=len(fls))
    info["seconds"] = round(time.time() - t0)
    with open(OUT / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info, default=str) + "\n")
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()

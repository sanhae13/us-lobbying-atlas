"""Step 9: knowledge-graph tables for the Graph tab.

  python scripts/09_graph.py --out .                       # uses data/ only
  python scripts/09_graph.py --out . --legislators raw/congress_legislators

--legislators points at the public-domain congress-legislators CSVs
(https://unitedstates.github.io/congress-legislators/, legislators-historical.csv
and legislators-current.csv). They fill in members who are linked to the
sample but are not in data/meta/legislators.csv (115th-118th, voting members only): mostly
sponsors of 111th-114th Congress bills that 2017-2024 lobbying reports name, and the
non-voting delegates (left out of the member lists, as in the 2025 project).
The filled rows are written to data/meta/legislators_other.csv, so later runs
and CI do not need the download.

Writes
  build/graph/nodes.parquet  node, kind, label, group, url
  build/graph/edges.parquet  src, dst, rel, year, weight, detail

Node ids carry their kind: firm:<firm_id>, leg:<bioguide_id>, bill:<bill_id>,
issue:<LDA issue code>, area:<policy area>. Relations:
  lobbied     firm -> bill     year, weight = mentions in that year's reports, detail = issue codes
  sponsored   leg  -> bill     year introduced
  issue       firm -> issue    year, weight = reports filed under that code
  area        bill -> area
  linked      firm -- leg      year, weight = bills linking them, detail = cosine of the two vectors
Rows whose bill_id is malformed are dropped.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from legmap import load  # noqa: E402
from legmap.issue_map import PARTY, industry  # noqa: E402

BILL_ID = re.compile(r"^(hr|s|hres|sres|hjres|sjres|hconres|sconres)\d+-1\d\d$")
PARTY_ABBR = {"Democrat": "D", "Republican": "R", "Independent": "I", "Libertarian": "L"}


def other_legislators(missing: set[str], src: Path | None, out: Path) -> pd.DataFrame:
    path = out / "data" / "meta" / "legislators_other.csv"
    if src is not None:
        h = pd.concat([pd.read_csv(src / f"legislators-{k}.csv", dtype=str) for k in ("historical", "current")])
        h = h[h.bioguide_id.isin(missing)].drop_duplicates("bioguide_id", keep="last")
        party = h.party.map(PARTY_ABBR).fillna(h.party.str[:1])
        chamber = h.type.map({"rep": "house", "sen": "senate"})
        title = h.type.map({"rep": "Rep.", "sen": "Sen."})
        name = (title + " " + h.last_name + ", " + h.first_name + " [" + party + "-" + h.state + "]")
        df = pd.DataFrame({"bioguide_id": h.bioguide_id, "name": name, "last_name": h.last_name,
                           "party": party, "state": h.state, "chamber": chamber})
        df.sort_values("bioguide_id").to_csv(path, index=False)
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["bioguide_id"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=".")
    p.add_argument("--legislators", default=None, help="folder with congress-legislators CSVs")
    a = p.parse_args()
    out = Path(a.out)
    t0 = time.time()

    bills = load.bills()
    firms = load.firms()
    fb = load.edges("firm_bill")
    bad = ~fb.bill_id.str.match(BILL_ID)
    dropped = fb[bad].bill_id.value_counts().to_dict()
    fb = fb[~bad]
    lb = load.edges("legislator_bill")
    fl = pd.read_parquet(load.data_dir() / "analysis" / "firm_legislator_cosine.parquet")
    li = load.lobbying_issues()

    leg = load.legislators().sort_values("congress").drop_duplicates("bioguide_id", keep="last")
    known = set(leg.bioguide_id)
    missing = (set(fl.bioguide_id) | set(lb.bioguide_id) | set(bills.sponsor_bioguide_id.dropna())) - known
    extra = other_legislators(missing, Path(a.legislators) if a.legislators else None, out)
    leg = pd.concat([leg, extra], ignore_index=True)

    # ---- nodes
    bill_ids = sorted(set(bills.bill_id) | set(fb.bill_id))
    bm = bills.set_index("bill_id").reindex(bill_ids)
    nodes = [
        pd.DataFrame({"node": "firm:" + firms.firm_id, "kind": "firm", "label": firms.name,
                      "group": [industry(n) for n in firms.sic], "url": ""}),
        pd.DataFrame({"node": "leg:" + leg.bioguide_id, "kind": "legislator",
                      "label": leg.name.fillna(leg.bioguide_id),
                      "group": leg.party.map(PARTY).fillna("Unknown"),
                      "url": "https://www.congress.gov/member/" + leg.bioguide_id}),
        pd.DataFrame({"node": ["bill:" + b for b in bill_ids], "kind": "bill",
                      "label": [f"{b}: {t}" if isinstance(t, str) else b for b, t in zip(bill_ids, bm.title)],
                      "group": bm.policy_area.fillna("(no policy area)").str.capitalize().to_numpy(),
                      "url": [load.bill_url(b) for b in bill_ids]}),
    ]
    codes = load.issue_codes()
    nodes.append(pd.DataFrame({"node": "issue:" + codes.code, "kind": "issue",
                               "label": codes.code + ": " + codes.description, "group": "Issue code", "url": ""}))
    areas = sorted(bills.policy_area.dropna().unique())
    nodes.append(pd.DataFrame({"node": ["area:" + x for x in areas], "kind": "area",
                               "label": [x.capitalize() for x in areas], "group": "Policy area", "url": ""}))
    nodes = pd.concat(nodes, ignore_index=True).drop_duplicates("node")

    # ---- edges
    year_of = pd.to_datetime(bills.set_index("bill_id").introduced_date, errors="coerce").dt.year
    li_g = li.groupby(["firm_id", "year", "issue_code"], as_index=False).n_reports.sum()
    edges = pd.concat([
        pd.DataFrame({"src": "firm:" + fb.firm_id, "dst": "bill:" + fb.bill_id, "rel": "lobbied",
                      "year": fb.year, "weight": fb.n_mentions.astype(float), "detail": fb.issue_codes.fillna("")}),
        pd.DataFrame({"src": "leg:" + lb.bioguide_id, "dst": "bill:" + lb.bill_id, "rel": "sponsored",
                      "year": lb.bill_id.map(year_of), "weight": 1.0, "detail": ""}),
        pd.DataFrame({"src": "firm:" + li_g.firm_id, "dst": "issue:" + li_g.issue_code, "rel": "issue",
                      "year": li_g.year, "weight": li_g.n_reports.astype(float), "detail": ""}),
        pd.DataFrame({"src": "bill:" + bills.bill_id[bills.policy_area.notna()],
                      "dst": "area:" + bills.policy_area.dropna(), "rel": "area",
                      "year": pd.NA, "weight": 1.0, "detail": ""}),
        pd.DataFrame({"src": "firm:" + fl.firm_id, "dst": "leg:" + fl.bioguide_id, "rel": "linked",
                      "year": fl.year, "weight": fl.n_bills.astype(float),
                      "detail": fl.cos_sim.round(3).astype("string").fillna("")}),
    ], ignore_index=True)
    edges["year"] = edges.year.astype("Int16")
    ok = edges.src.isin(nodes.node) & edges.dst.isin(nodes.node)
    orphan = int((~ok).sum())
    edges = edges[ok]

    g = out / "build" / "graph"
    g.mkdir(parents=True, exist_ok=True)
    nodes.to_parquet(g / "nodes.parquet", index=False, compression="zstd")
    edges.to_parquet(g / "edges.parquet", index=False, compression="zstd")
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "step": "09_graph",
            "nodes": nodes.kind.value_counts().to_dict(), "edges": edges.rel.value_counts().to_dict(),
            "dropped_malformed_bill_ids": dropped, "edges_without_node": orphan,
            "legislators_filled": len(extra), "legislators_still_missing": len(missing - set(extra.bioguide_id)),
            "size_mb": round(sum(f.stat().st_size for f in g.glob("*.parquet")) / 1e6, 2),
            "seconds": round(time.time() - t0, 1)}
    with open(out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

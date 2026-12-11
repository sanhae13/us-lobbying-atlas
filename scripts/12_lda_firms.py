"""Step 12: our own firm ids, built only from LDA.gov client records.

  python scripts/12_lda_firms.py --out .

A firm hires several lobbying registrants, and each registrant files it as a
separate LDA client record, often under a slightly different name
("WAL-MART STORES INC", "WALMART INC."). Client records are grouped into one
firm when
  1. they are the same LDA client record (client.id), except records a lobbying
     firm reuses for several clients ("X ON BEHALF OF Y"), or
  2. their normalised names are equal (legmap.lda.norm_name: case, punctuation,
     legal suffixes, "on behalf of" wrappers), or
  3. one normalised name is the other plus extra trailing words: any words when
     the shorter name has 2+ words ("AMERICAN AIRLINES" / "AMERICAN AIRLINES GROUP"),
     only generic words (SERVICES, SYSTEMS, ...) when it has one ("CLOROX SERVICES"), or
  4. the names differ by one letter, are at least 8 letters long and have 2+ words
     ("PROCTER AND GAMBLE" / "PROCTOR AND GAMBLE"), or differ only by spaces
     ("EXXONMOBIL" / "EXXON MOBIL", "WAL-MART" / "WALMART"), or
  5. a name says "formerly known as" the other.
A renamed LDA client record (rule 1) links its names only when they share a word.
Ownership (subsidiaries, acquisitions) is not inferred, so a parent and a
subsidiary that lobby under different names stay separate firms.

Writes
  data/meta/firms.csv      firm_id, name, norm, n_filings, n_client_records, first_year, last_year, description
  data/lda/client_firm.csv     client_id (LDA), client_name, norm, firm_id, rule that linked it
  raw/audit/firm_crosswalk.csv (private, gitignored) LobbyView lob_id <-> our firm_id via shared
                               filings, for checking the grouping against LobbyView's
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from legmap.lda import _OBO, norm_name  # noqa: E402

_FKA = re.compile(r"\b(?:F/?K/?A|FORMERLY(?: KNOWN AS)?)\.?\s+([^()]+)", re.I)

GENERIC = frozenset("SERVICES SERVICE SYSTEMS SYSTEM INTERNATIONAL GLOBAL WORLDWIDE COMPANIES ENTERPRISES "
                    "TECHNOLOGIES TECHNOLOGY USA US AMERICA AMERICAS NORTH OF INDUSTRIES CORPORATE PHARMACEUTICAL "
                    "PHARMACEUTICALS PHARMA LABORATORIES LABS HEALTHCARE BUSINESS ADMINISTRATIVE SOLUTIONS".split())


class UnionFind:
    def __init__(self):
        self.p, self.why = {}, {}

    def find(self, a):
        p = self.p
        p.setdefault(a, a)
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a, b, why):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra
            self.why.setdefault(b, why)


def one_edit(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, t = (a, b) if len(a) < len(b) else (b, a)
    i = next((k for k in range(len(s)) if s[k] != t[k]), len(s))
    return s[i:] == t[i + 1:]


def group(names: list[str], pairs: list[tuple[str, str, str]]) -> tuple[dict, dict]:
    """pairs: (name, name, reason) links found outside the name rules."""
    uf = UnionFind()
    for n in names:
        uf.find(n)
    for a, b, why in pairs:
        uf.union(a, b, why)
    compact = {}
    for n in names:  # "WAL MART" / "WALMART", "BALLY S" / "BALLYS"
        c = n.replace(" ", "")
        if c in compact:
            uf.union(compact[c], n, "same letters")
        compact.setdefault(c, n)
    toks = {n: n.split() for n in names}
    by_first = {}
    for n in names:
        if toks[n]:
            by_first.setdefault(toks[n][0], []).append(n)
    for ns in by_first.values():
        for a in ns:
            ta = toks[a]
            for b in ns:
                tb = toks[b]
                if len(tb) > len(ta) and tb[:len(ta)] == ta and (len(ta) >= 2 or set(tb[len(ta):]) <= GENERIC):
                    uf.union(a, b, "name + extra words")
    by_head = {}
    for n in names:
        if len(n) >= 8 and " " in n:
            by_head.setdefault(n[:3], []).append(n)
    for ns in by_head.values():
        for i, a in enumerate(ns):
            for b in ns[i + 1:]:
                if one_edit(a, b):
                    uf.union(a, b, "one letter apart")
    return {n: uf.find(n) for n in names}, uf.why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path, help="original project folder, for the private LobbyView audit")
    a = ap.parse_args()
    f = pd.read_parquet(a.out / "data/lda/filings.parquet")
    f["norm"] = f.client_name.map(norm_name)

    pairs = []
    obo = f.client_name.str.contains(_OBO)
    for ns in f[~obo].groupby("client_id").norm.unique():  # renamed record: only if a word is shared
        pairs += [(ns[0], b, "same LDA client record") for b in ns[1:] if set(ns[0].split()) & set(b.split())]
    for raw in f.client_name.unique():  # "NEW NAME (FORMERLY KNOWN AS OLD NAME)"
        m = _FKA.search(raw)
        if m and norm_name(m.group(1)):
            pairs.append((norm_name(raw), norm_name(m.group(1)), "formerly known as"))
    root, why = group(sorted(f.norm.unique()), pairs)
    f["root"] = f.norm.map(root)

    firms = (f.groupby("root")
             .agg(name=("client_name", lambda s: Counter(s).most_common(1)[0][0]),
                  n_filings=("filing_uuid", "size"), n_client_records=("client_id", "nunique"),
                  first_year=("year", "min"), last_year=("year", "max"),
                  description=("client_description", lambda s: Counter(x for x in s if x).most_common(1)[0][0]
                               if any(s) else ""))
             .reset_index().rename(columns={"root": "norm"})
             .sort_values("norm").reset_index(drop=True))
    firms.insert(0, "firm_id", [f"F{i:04d}" for i in range(1, len(firms) + 1)])
    fid = dict(zip(firms.norm, firms.firm_id))
    f["firm_id"] = f.root.map(fid)

    meta = a.out / "data/meta"
    firms.to_csv(meta / "firms.csv", index=False)
    cf = (f.groupby(["client_id", "client_name", "norm", "firm_id"]).size().rename("n_filings").reset_index())
    cf["rule"] = cf.norm.map(lambda n: "same name" if root[n] == n else why.get(n, "same name"))
    cf.to_csv(a.out / "data/lda/client_firm.csv", index=False)
    f[["filing_uuid", "firm_id"]].to_csv(a.out / "data/lda/filing_firm.csv", index=False)

    info = dict(step="12_lda_firms", time=time.strftime("%Y-%m-%d %H:%M:%S"), firms=len(firms),
                client_records=int(f.client_id.nunique()), names=int(f.norm.nunique()),
                rules=cf.rule.value_counts().to_dict())
    if a.src:  # private comparison with LobbyView's firm grouping (stays in raw/, never committed)
        t = pd.read_csv(a.src / "Data/lobbyview/text.csv", usecols=["report_uuid", "lob_id"]).drop_duplicates()
        x = f.merge(t, left_on="filing_uuid", right_on="report_uuid")
        cw = x.groupby(["lob_id", "firm_id"]).size().rename("n_filings").reset_index()
        audit = a.out / "raw/audit"
        audit.mkdir(parents=True, exist_ok=True)
        cw.to_csv(audit / "firm_crosswalk.csv", index=False)
        split = cw.groupby("lob_id").firm_id.nunique()
        merged = cw.groupby("firm_id").lob_id.nunique()
        info["audit_vs_lobbyview"] = dict(
            lobbyview_firms=int(split.size), split_into_several=int((split > 1).sum()),
            our_firms_spanning_several_lobbyview=int((merged > 1).sum()),
            filings_in_one_to_one=int(cw[cw.lob_id.map(split).eq(1) & cw.firm_id.map(merged).eq(1)].n_filings.sum()))
    with open(a.out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

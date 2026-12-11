"""Build the labelled query sets (eval/queries.jsonl) from build/rag/docs.parquet and the
hand-written files in eval/. Run from the repo root: python eval/build_queries.py

Sets
  A_bill_number       "What is H.R. 2420 (2021) about?"  relevant = that bill (random sample)
  B_bill_paraphrase   question written without the bill's title words  relevant = that bill and
                      same-titled reintroductions in other Congresses
  C_lobby_paraphrase  firm described by industry, issue paraphrased  relevant = every description
                      of that firm, year and issue code
  D_firm_year_issue   "What did <firm> lobby on about <issue> in <year>?"  relevant = that group
  E_topic             topical question; silver relevance = text matches a regex of the topic's
                      key terms, chosen so the question itself avoids those terms
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "eval"
d = pd.read_parquet(ROOT / "build/rag/docs.parquet")
bills = d[d.kind == "bill"]
lobby = d[d.kind == "lobby"]
Q = []
PFX = {"hr": "H.R.", "s": "S.", "hres": "H.Res.", "sres": "S.Res.", "hjres": "H.J.Res.", "sjres": "S.J.Res."}

# A. bill number questions
b0 = bills[bills.doc_id.str.endswith("#0")]
for r in b0.sample(40, random_state=11).itertuples():
    typ, num = re.match(r"([a-z]+)(\d+)-", r.ref).groups()
    if typ not in PFX:
        continue
    Q.append(dict(set="A_bill_number", q=f"What is {PFX[typ]} {num} ({r.year}) about?", rel=[f"bill:{r.ref}"]))

# B. paraphrased bill questions; companions = same title without the year
def norm_title(t):
    t = t.split("\n")[0].split(": ", 1)[-1]
    t = re.sub(r"\[.*\]$", "", t)
    return re.sub(r"\s+of\s+20\d\d|\s+20\d\d", "", t).strip().lower()
bt = b0.assign(nt=b0.text.map(norm_title))
for line in open(W / "paraphrase_bills.tsv", encoding="utf-8"):
    doc, q = line.rstrip("\n").split("\t")
    ref = doc.split(":", 1)[1].split("#")[0]
    nt = bt[bt.ref == ref].nt.iloc[0]
    rel = sorted(set(bt[bt.nt == nt].ref)) if len(nt) > 12 else [ref]
    Q.append(dict(set="B_bill_paraphrase", q=q, rel=[f"bill:{x}" for x in rel]))

# C. paraphrased lobbying questions; duplicates = same firm, same body
for line in open(W / "paraphrase_lobby.tsv", encoding="utf-8"):
    doc, q = line.rstrip("\n").split("\t")
    r = lobby[lobby.doc_id == doc].iloc[0]
    same = lobby[(lobby.ref == r.ref) & (lobby.year == r.year) & (lobby.issue == r.issue)].doc_id
    Q.append(dict(set="C_lobby_paraphrase", q=q, rel=sorted(same)))

# D. firm + issue + year questions (relevant = every doc of that firm-year-issue)
def short(n):
    n = re.sub(r"\(.*?\)", "", n)
    n = re.sub(r",?\s+(INC\.?|CORPORATION|CORP\.?|COMPANY|CO\.?|LLC|L\.L\.C\.|PLC|LTD\.?|HOLDINGS|GROUP)\b", "", n, flags=re.I)
    return n.strip(" ,").title()
codes = lobby.text.str.extract(r"\(\d{4}, ([A-Z]{3}) ([^)]*)\)")
g = lobby.assign(desc=codes[1]).groupby(["ref", "year", "issue"])
keys = pd.Series(list(g.groups)).sample(40, random_state=5)
for ref, year, issue in keys:
    grp = g.get_group((ref, year, issue))
    firm = short(grp.firm.iloc[0])
    Q.append(dict(set="D_firm_year_issue", q=f"What did {firm} lobby on about {grp.desc.iloc[0].lower()} in {year}?",
                  rel=sorted(grp.doc_id)))

# E. topical questions with regex (silver) relevance
for line in open(W / "topics.tsv", encoding="utf-8"):
    q, pat = line.rstrip("\n").split("\t")
    Q.append(dict(set="E_topic", q=q, pattern=pat))

with open(W / "queries.jsonl", "w", encoding="utf-8") as fh:
    for x in Q:
        fh.write(json.dumps(x) + "\n")
print(pd.Series([x["set"] for x in Q]).value_counts())
for s in ["A_bill_number", "B_bill_paraphrase", "D_firm_year_issue"]:
    print([x for x in Q if x["set"] == s][:2])

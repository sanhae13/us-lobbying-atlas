"""Tables of the retrieval evaluation (numbers from eval/results/), for the app's Data tab and the web export."""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "eval" / "results"
CURRENT = "current (RRF k=60, 1:1, pool 200, per_ref 2, k 20)"

# parameter, value shown, result key in fusion.json
SETTINGS = [
    ("Search mode", "hybrid: dense + BM25 (current)", CURRENT),
    ("Search mode", "dense only", "dense only"),
    ("Search mode", "BM25 only", "BM25 only"),
    ("RRF constant k", "5", "RRF k=5"),
    ("RRF constant k", "20", "RRF k=20"),
    ("RRF constant k", "60 (current)", CURRENT),
    ("RRF constant k", "120", "RRF k=120"),
    ("Weight dense : BM25", "1 : 1 (current)", CURRENT),
    ("Weight dense : BM25", "2 : 1", "weights dense:BM25 = 2:1"),
    ("Weight dense : BM25", "1 : 2", "weights dense:BM25 = 1:2"),
    ("Candidates per ranking", "50", "pool 50"),
    ("Candidates per ranking", "200 (current)", CURRENT),
    ("Candidates per ranking", "1000", "pool 1000"),
    ("Max docs per bill / firm-year", "1", "per_ref 1"),
    ("Max docs per bill / firm-year", "2 (current)", CURRENT),
    ("Max docs per bill / firm-year", "3", "per_ref 3"),
    ("Max docs per bill / firm-year", "no cap", "per_ref off"),
    ("bge query prefix", "on (current)", CURRENT),
    ("bge query prefix", "off", "no bge query prefix"),
    ("Bill-number routing", "off (baseline)", CURRENT),
    ("Bill-number routing", "on (current app)", "current + bill-number routing"),
]

GROUPS = pd.DataFrame([
    ("A. Bill number", 40, "What is H.R. 2420 (2021) about?", "that bill"),
    ("B. Bill, paraphrased", 45, "posthumous congressional honor for the Queen of Soul singer",
     "that bill and its same-titled reintroductions"),
    ("C. Lobbying, paraphrased", 25, "soft drink company lobbying on GILTI and a global minimum tax",
     "that firm's descriptions for that year and issue code"),
    ("D. Firm + issue + year", 40, "What did Skywater Technology Foundry lobby on about manufacturing in 2019?",
     "that firm-year-issue group"),
    ("E. Topic", 22, "forever chemicals contaminating drinking water",
     "documents matching the topic's key terms (pfas, perfluoro, ...)"),
], columns=["Question group", "Questions", "Example", "Counts as found"])


def load_results(name):
    f = RESULTS / f"{name}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _known(s):
    return s["known_item_avg"]


def settings_table(fusion: dict) -> pd.DataFrame:
    base = _known(fusion[CURRENT])["hit@5"]
    rows = []
    for param, value, key in SETTINGS:
        s = fusion[key]
        k = _known(s)
        rows.append({"Parameter": param, "Value tested": value, "Found in top 5": k["hit@5"],
                     "Found in top 20": k["hit@20"], "MRR": k["MRR"], "Topic precision@10": s["E_topic"]["P@10"],
                     "Top 5 vs baseline": round(k["hit@5"] - base, 3)})
    return pd.DataFrame(rows)


def groups_table(fusion: dict) -> pd.DataFrame:
    rows = []
    for label, key in [("hybrid (baseline)", CURRENT), ("dense only", "dense only"), ("BM25 only", "BM25 only"),
                       ("hybrid + bill-number routing (current app)", "current + bill-number routing")]:
        s = fusion[key]
        rows.append({"Search": label, "A. Bill number": s["A_bill_number"]["hit@5"],
                     "B. Bill, paraphrased": s["B_bill_paraphrase"]["hit@5"],
                     "C. Lobbying, paraphrased": s["C_lobby_paraphrase"]["hit@5"],
                     "D. Firm + issue + year": s["D_firm_year_issue"]["hit@5"],
                     "E. Topic (precision@10)": s["E_topic"]["P@10"]})
    return pd.DataFrame(rows)


def k_table(fusion: dict) -> pd.DataFrame:
    by_k = fusion["_recall_by_k"]
    return pd.DataFrame([{"Documents passed to Claude (k)": int(k) if int(k) != 20 else "20 (current)",
                          "Questions whose answer is among them": v,
                          "Extra prompt tokens vs k = 20 (approx.)": (int(k) - 20) * 100} for k, v in by_k.items()])


def models_table(models: dict) -> pd.DataFrame:
    rows = []
    for name, v in models.items():
        if not isinstance(v, dict) or "hybrid" not in v:
            continue
        h = v["hybrid"]
        rows.append({"Embedding model": name, "Dimensions": v["dim"], "Seconds per 1,000 docs (CPU)": v["sec_per_1000_docs"],
                     "Found in top 5": _known(h)["hit@5"], "Found in top 20": _known(h)["hit@20"], "MRR": _known(h)["MRR"],
                     "C. Lobbying, top 5": h["C_lobby_paraphrase"]["hit@5"], "Topic precision@10": h["E_topic"]["P@10"]})
    return pd.DataFrame(rows)


def context_table(context: dict) -> pd.DataFrame:
    rows = {}
    for key, v in context.items():
        k, mb = (p.split("=")[1] for p in key.split(", "))
        rows.setdefault(f"k = {k}" + (" (current)" if k == "20" else ""), {})[
            f"graph facts for {mb} bills" + (" (current)" if mb == "12" else "")] = v["median_tokens"]
    return pd.DataFrame(rows).T.rename_axis("Documents").reset_index()

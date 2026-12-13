"""Data tab: how the Ask tab's search and the Graph tab were tested (numbers from eval/results/)."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "eval" / "results"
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


def _load(name):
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


def render_eval():
    fusion, models, context, graph = (_load(n) for n in ("fusion", "models", "context", "graph"))
    if fusion is None:
        st.info("Evaluation results are missing. Run `python eval/run_experiments.py fusion context graph`.")
        return
    st.subheader("How the Ask tab's search was tested")
    st.markdown(
        "We wrote 172 questions with known answers and checked whether search puts a correct document "
        "among those passed to Claude. Only retrieval was measured, not Claude's answers. "
        "**Found in top 5 / top 20**: share of questions with a correct document in the first 5 / 20 results "
        "(groups A-D). **MRR**: 1 / rank of the first correct document. **Topic precision@10**: share of the "
        "first 10 results that are on topic (group E; a lower bound). With 22-45 questions per group, "
        "differences under about 0.05 are noise.")
    st.dataframe(GROUPS, hide_index=True, use_container_width=True)

    st.markdown("**Search settings** (full index, 110,070 documents). The baseline is hybrid search with "
                "RRF k=60, equal weights, 200 candidates, 2 docs per source and k=20, without bill-number "
                "routing; each row changes one setting. The app now runs the baseline plus routing.")
    st.dataframe(settings_table(fusion), hide_index=True, use_container_width=True)
    st.markdown(
        "Hybrid search is the only setting that works for every question group. The RRF constant, the "
        "candidate pool, the per-source cap and the query prefix change results by 0.03 or less. "
        "Moving weight to one side wins one group and loses another.")

    st.markdown("**By question group** (found in top 5)")
    st.dataframe(groups_table(fusion), hide_index=True, use_container_width=True)
    st.markdown(
        "Dense search never finds a bill by its number. Bill numbers repeat in every Congress and the "
        "documents do not carry the year, so the right bill ranks first for only 13% of number questions. "
        "The app now sends a named bill straight to the top (a year, \"117th Congress\" or \"-117\" picks "
        "the Congress), which fixes this without changing any other group.")

    st.markdown("**How many documents to pass to Claude**")
    st.dataframe(k_table(fusion), hide_index=True)
    st.markdown("Recall keeps rising past 20 (0.86 at 20, 0.89 at 30, 0.94 at 50), at about 100 prompt "
                "tokens per extra document.")

    if models:
        st.markdown(f"**Embedding models** (subset of {models['n_docs']:,} documents, so values are higher than "
                    "above; compare rows with each other; hybrid search with each model)")
        st.dataframe(models_table(models), hide_index=True, use_container_width=True)
        st.markdown(
            "e5-small-v2 finds more lobbying paraphrases at the same cost, but the deployed app's encoder "
            "(fastembed) does not include it. bge-base is 3.5 times slower for no clear gain; MiniLM is worse.")
    if context:
        st.markdown("**Prompt size sent to Claude** (median tokens per question, about 4 characters per token)")
        st.dataframe(context_table(context), hide_index=True)
    if graph:
        st.markdown("**Knowledge graph**")
        st.dataframe(pd.DataFrame([
            ("Firm-legislator pairs (all years)", f"{graph['firm_legislator_pairs']:,}"),
            ("Pairs linked by 2+ / 3+ / 5+ bills",
             " / ".join(f"{graph['share_pairs_weight_ge'][t]:.0%}" for t in ("2", "3", "5"))),
            ("Firms with more than 10 linked legislators", f"{graph['firms_with_more_than_10_legislators']:,}"),
            ("...of which the 10th place is a tie among 5+ legislators",
             f"{graph['share_where_10th_slot_ties_with_5_or_more']:.0%}"),
            ("Bills lobbied by more than 8 sample firms", f"{graph['share_bills_with_more_than_8_firms']:.1%}"),
        ], columns=["Measure", "Value"]), hide_index=True)
        st.markdown(
            "The Graph tab shows the strongest legislators per firm, and most firms have many legislators "
            "tied at the cut-off. Ties are now broken by the cosine similarity of the two vectors, then by "
            "id, so the same firm always shows the same legislators. Full write-up: `docs/retrieval_eval.md`.")

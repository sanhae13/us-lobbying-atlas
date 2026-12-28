"""Data tab: how the Ask tab's search and the Graph tab were tested (tables from legmap.eval_tables)."""
import pandas as pd
import streamlit as st

from legmap.eval_tables import (
    GROUPS,
    context_table,
    groups_table,
    k_table,
    load_results,
    models_table,
    settings_table,
)


def render_eval():
    fusion, models, context, graph = (load_results(n) for n in ("fusion", "models", "context", "graph"))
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

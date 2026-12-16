"""Ask tab: questions answered from bill summaries and lobbying text, with citations.

Search (dense + keyword, see legmap.rag) always runs locally. Writing an answer
uses the Claude API key the person types into this tab. The key lives only in
this browser session; the app never reads a key from .env, environment
variables or a local login. Without a key the tab shows the sources only.
"""
import re

import pandas as pd
import streamlit as st

from legmap import load, rag

PRICE = {"claude-sonnet-5-5": (2.0, 10.0), "claude-sonnet-5": (2.0, 10.0),  # Sonnet 5: refusal fallback
         "claude-haiku-5-5": (0.10, 0.50)}  # $ per 1M tokens in/out
EXAMPLES = [
    "Which firms lobbied on telehealth bills in 2020?",
    "What did pharmaceutical companies lobby for on drug pricing in 2019?",
    "Who sponsored bills on biosimilars, and which firms lobbied on them?",
    "How did lobbying about tariffs on Chinese imports change between 2018 and 2019?",
]


@st.cache_resource(show_spinner="Loading the search index (first time only)...")
def _warm():
    rag.index()
    rag.embed_query("warm up")
    return True


@st.cache_data(show_spinner=False)
def _issue_codes():
    c = load.issue_codes()
    return dict(zip(c.code, c.description))


def _link_citations(text: str, srcs: list[dict]) -> str:
    """[S3] -> a link to the bill page when the source is about one bill."""
    def sub(m):
        i = int(m.group(1))
        if not 1 <= i <= len(srcs):
            return f"**[S{i}?]**"
        s = srcs[i - 1]
        ids = [b for b in s["bill_ids"].split(",") if b]
        if s["kind"] in ("bill", "graph") and ids:
            return f"[[S{i}]]({load.bill_url(ids[0])})"
        return f"[S{i}]"
    return re.sub(r"\[S(\d+)\]", sub, text)


def _sources_table(srcs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([dict(source=s["sid"], type=s["kind"], year=s["year"],
                              bills=s["bill_ids"].replace(",", ", "), text=s["text"][:400]) for s in srcs])


def render_ask():
    if not rag.available():
        url, sha = rag.index_source()
        if not url:
            st.warning("The search index is missing. Run `python scripts/10_rag_index.py --out .` first "
                       "(needs `pip install -r requirements-rag.txt`), or set LEGMAP_INDEX_URL to a "
                       "prebuilt index zip.")
            return
        try:
            with st.spinner("Downloading the search index (about 126 MB, first visit only)..."):
                rag.download_index(url, sha)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not download the search index: {e}")
            return
    codes = _issue_codes()

    st.subheader("Ask about bills and lobbying, 2017-2024")
    st.caption("Answers use only the retrieved bill summaries, lobbying descriptions and graph links, "
               "and cite them as [S#]. The firm sample is about 1,150 companies, not all lobbying.")

    with st.form("ask"):
        # A key, not value=: a widget whose value= changes between runs is a new widget, so after the
        # first answer the next edit was thrown away and the previous question asked again.
        q = st.text_area("Question", key="ask_q", height=80, placeholder=f"e.g. {EXAMPLES[0]}")
        c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
        years = c1.slider("Years", 2017, 2024, (2017, 2024))
        kinds = c2.multiselect("Search in", ["bill", "lobby"], default=["bill", "lobby"],
                               format_func={"bill": "Bill summaries", "lobby": "Lobbying reports"}.get)
        issue = c3.selectbox("Lobbying issue code", [None, *codes], index=None,
                             format_func=lambda c: f"{c}: {codes[c]}" if c else "Any")
        model_label = c4.selectbox("Model", list(rag.MODELS))
        key = st.text_input("Your Claude API key (to write an answer)", type="password",
                            help="Get one at platform.claude.com. It is used for this request only, "
                                 "is not saved, and is billed to your account. Leave empty to see sources only.")
        st.caption("Your key is sent only to the Claude API, through this app's server, to write this answer. "
                   "It is not saved, logged or shown anywhere and is kept only while this browser tab is open. "
                   "[See the code](https://github.com/sanhae13/us-lobbying-atlas/blob/main/app/ask_tab.py)")
        go = st.form_submit_button("Ask", type="primary")
    with st.expander("Example questions"):
        for e in EXAMPLES:
            st.markdown(f"- {e}")

    if go and q.strip() and kinds:
        _warm()
        sq, tr = q, None
        if key and rag.needs_translation(q):
            try:
                with st.spinner("Translating the question for search..."):
                    tr = rag.english_query(q, api_key=key.strip())
                sq = tr["query"]
            except Exception:  # noqa: BLE001 (search with the original words instead)
                tr = None
        with st.spinner("Searching..."):
            hits = rag.search(sq, k=20, years=years, kinds=tuple(kinds), issue=issue)
            facts = rag.expand(hits, years=years)
            srcs = rag.sources(hits, facts)
        res = dict(q=q, sq=sq, tr=tr, hits=hits, facts=facts, srcs=srcs, answer=None, error=None)
        if not key:
            res["error"] = "Showing sources only. Enter your Claude API key above to get a written answer."
        elif srcs:
            try:
                with st.spinner(f"Writing the answer with {model_label}..."):
                    res["answer"] = rag.answer(q, srcs, api_key=key.strip(), model=rag.MODELS[model_label])
            except Exception as e:  # bad key, network, rate limit: show the sources anyway
                res["error"] = f"Claude API call failed ({type(e).__name__}). Check the key and try again."
        st.session_state.ask_res = res

    res = st.session_state.get("ask_res")
    if not res:
        return
    srcs = res["srcs"]
    if res.get("tr"):
        st.caption(f"Searched in English as: “{res['sq']}”")
    elif rag.needs_translation(res["q"]):
        st.info("Search works in English. Ask in English, or enter your API key to have the question "
                "translated for the search.")
    if not srcs:
        st.info("Nothing matched. Try a wider year range or other words.")
        return
    a = res["answer"]
    if a:
        if a["stop_reason"] == "refusal":
            st.warning("The model declined to answer this question.")
        st.markdown(_link_citations(a["text"], srcs))
        chk = rag.check_citations(a["text"], len(srcs))
        if chk["unknown"]:
            st.warning(f"Cites sources that do not exist: {', '.join(f'S{c}' for c in chk['unknown'])}")
        if chk["uncited"]:
            with st.expander(f"{len(chk['uncited'])} sentence(s) without a citation, check these"):
                for s in chk["uncited"]:  # escaped, or "2691) and ..." renders as a numbered list
                    st.markdown("- " + re.sub(r"([\\`*_{}\[\]()#+\-.!|>~<])", r"\\\1", s))
        pin, pout = PRICE.get(a["model"], (0, 0))
        cost = (a["input_tokens"] * pin + a["output_tokens"] * pout) / 1e6
        if res.get("tr"):  # the Haiku call that translated the question
            tin, tout = PRICE[rag.TRANSLATE_MODEL]
            cost += (res["tr"]["input_tokens"] * tin + res["tr"]["output_tokens"] * tout) / 1e6
        st.caption(f"{a['model']} · {a['input_tokens']:,} input + {a['output_tokens']:,} output tokens "
                   f"· about ${cost:.3f} · cited {len(chk['cited'])} of {len(srcs)} sources")
    elif res["error"]:
        st.info(res["error"])

    st.markdown(f"**Sources** ({len(res['hits'])} documents, {len(res['facts'])} bills with graph links)")
    st.dataframe(_sources_table(srcs), hide_index=True, width="stretch",
                 column_config={"text": st.column_config.TextColumn(width="large")})
    if len(res["facts"]):
        with st.expander("Bills found: sponsor and lobbying firms (from the knowledge graph)"):
            st.dataframe(res["facts"], hide_index=True, width="stretch",
                         column_config={"url": st.column_config.LinkColumn("link", display_text="Congress.gov")})

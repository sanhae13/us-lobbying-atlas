"""US Lobbying Atlas: explore 2017-2024 bills, lobbying firms and legislators.

Run:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis_tab import render_analysis  # noqa: E402
from ask_tab import render_ask  # noqa: E402
from eval_section import render_eval  # noqa: E402
from graph_tab import render_graph  # noqa: E402
from legmap import align, graph, issue_map, load, vecs  # noqa: E402
from map_tab import render_map  # noqa: E402

st.set_page_config(page_title="US Lobbying Atlas", layout="wide", initial_sidebar_state="collapsed")

# The sidebar opens from a menu (three-line) button instead of Streamlit's arrow.
st.markdown("""<style>
[data-testid="stExpandSidebarButton"] span, [data-testid="stSidebarCollapsedControl"] button span {display: none;}
[data-testid="stExpandSidebarButton"]::before, [data-testid="stSidebarCollapsedControl"] button::before {
  content: "\\2630"; font-size: 1.4rem; line-height: 1;}
.atlas-note {margin-top: 1.6rem; padding-top: 1rem; border-top: 1px solid rgba(128,128,128,.35);}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    year = st.select_slider("Year", options=list(load.YEARS), value=2020)
    st.caption("Each year has its own vector space. Compare items only within a year.")
    st.markdown('<div class="atlas-note"></div>', unsafe_allow_html=True)
    st.markdown("### About")
    st.markdown(
        "**US Lobbying Atlas** places U.S. bills, corporate lobbying clients and members of Congress "
        "in the same word-vector space, one space per year, for **2017-2024** "
        "(115th-118th Congress).\n\n"
        "Bills, firms and legislators are each the average of the word vectors of their text: the "
        "bill text, the firm's lobbying descriptions in LDA reports, and the bills the member "
        "sponsored or cosponsored that year. A firm is linked to a bill when its lobbying report names the bill, and to a "
        "legislator when that member sponsored or cosponsored such a bill. Similarity is the "
        "cosine of the two vectors.")
    st.markdown(
        '<div class="atlas-note"><b>What the links do not mean.</b> A link or a high similarity does '
        "not show a real relationship, contact or influence between a firm and a legislator. It "
        "shows how close a firm's lobbying issues, the bills of that time and the legislators who "
        "sponsored them are in text.<br><br>The data was collected and processed for contextual "
        "understanding and for retrieval-augmented answers (the Ask tab), not to measure lobbying "
        "effects.</div>", unsafe_allow_html=True)

st.title("US Lobbying Atlas")
st.info("The atlas has moved to **[lobby-atlas.xsellem.com](https://lobby-atlas.xsellem.com/)**. It opens faster and never sleeps. "
        "This older version is no longer updated.")
st.caption(f"U.S. bills (115th-118th Congress) and corporate lobbying, 2017-2024, "
           f"placed in yearly word-vector spaces. Showing **{year}**; open the ☰ menu at the top "
           "left to change the year and read how links are made.")

tab_map, tab_words, tab_graph, tab_ask, tab_analysis, tab_data = st.tabs(
    ["Issue map", "Words", "Graph", "Ask", "Analysis", "Data"])


@st.cache_data(show_spinner=False)
def neighbors(period: str, word: str, k: int):
    words, m = align.space(period)
    return vecs.word_neighbors(words, m, word, k)


@st.cache_data(show_spinner=False)
def vocab(period: str):
    words, _ = align.space(period)
    return words.sort_values("count", ascending=False)


with tab_words:
    quarters = align.quarterly_dir().exists()
    c0, c1, c2 = st.columns([1, 2, 1])
    q = c0.selectbox("Quarter", ["Whole year", "Q1", "Q2", "Q3", "Q4"] if quarters else ["Whole year"],
                     help="Quarterly spaces are trained on one quarter's bills (663-3,601 each), so rare "
                          "words have noisier neighbors than in the yearly space.")
    period = str(year) if q == "Whole year" else f"{year}q{q[1]}"
    label = str(year) if q == "Whole year" else f"{year} {q}"
    st.subheader(f"Word neighbors in {label} bill text")
    word = c1.text_input("Word", value="pandemic").strip().lower()
    k = c2.number_input("Neighbors", 5, 50, 15)
    res = neighbors(period, word, int(k))
    if word and res.empty:
        st.info(f"'{word}' is not in the {label} vocabulary "
                f"({'words appearing at least 5 times' if q == 'Whole year' else 'words kept: 30+ uses'}).")
    else:
        st.dataframe(res, hide_index=True, width="stretch")
    st.caption("Cosine similarity in the 300-d Word2Vec space trained on that period's bill texts. "
               "To follow a word across years, use the Analysis tab.")
    with st.expander("Most frequent words in this period"):
        st.dataframe(vocab(period).head(200), hide_index=True, width="stretch")

with tab_map:
    if issue_map.coords_path().exists():
        render_map(year)
    else:
        st.warning("Map coordinates are missing. Run `python scripts/08_map_coords.py --out .` first.")

with tab_graph:
    if graph.graph_dir().joinpath("edges.parquet").exists():
        render_graph(year)
    else:
        st.warning("Graph tables are missing. Run `python scripts/09_graph.py --out .` first.")

with tab_ask:
    render_ask()

with tab_analysis:
    render_analysis()


@st.cache_data(show_spinner=False)
def counts():
    return {
        "Firms": len(load.firms()),
        "Legislators": load.legislators().bioguide_id.nunique(),
        "Bills": len(load.bills()),
        "Lobbying issue texts": len(load.lobbying_issues()),
        "Firm-bill links": len(load.edges("firm_bill")),
        "Firm-legislator links": len(load.edges("firm_legislator")),
    }


with tab_data:
    st.subheader("What is in the data")
    cols = st.columns(3)
    for i, (name, n) in enumerate(counts().items()):
        cols[i % 3].metric(name, f"{n:,}")
    st.markdown(
        "Firms are a sample of 1,156 companies that lobbied (mostly publicly traded), not all lobbying "
        "clients; their filings were collected from LDA.gov and grouped into firms by name. Industries are "
        "SEC SIC codes. Bill texts and bill records come from govinfo.gov. A firm and a legislator are "
        "linked in a year when the firm lobbied on a bill the legislator sponsored or cosponsored. "
        "See `DATA_SOURCES.md`.")
    st.divider()
    render_eval()

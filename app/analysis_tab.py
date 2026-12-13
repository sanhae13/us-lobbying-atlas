"""Analysis tab: four descriptive analyses (see docs/analysis.md)."""
import plotly.express as px
import streamlit as st

from legmap import align, analysis, load


@st.cache_data(show_spinner=False)
def _shift(word: str, quarterly: bool):
    return analysis.word_shift(word, quarterly=quarterly)


@st.cache_data(show_spinner=False)
def _tables():
    return (analysis.proximity_by_industry(), analysis.issue_shift(), analysis.proximity_by_party(),
            analysis.party_share_vs_proximity())


def _word_section():
    st.markdown("#### 1. How the context of an event word changes")
    st.caption("Each year (and quarter) has its own Word2Vec space trained on that period's bill texts. "
               "The spaces are rotated onto the 2022 space with orthogonal Procrustes on the 5,000 most "
               "frequent shared words, so a word's vectors can be compared across periods. A low cosine to "
               "the previous period means the bills used the word in a new context.")
    c1, c2 = st.columns([2, 1])
    word = c1.selectbox("Word", list(analysis.WORDS) + ["(type another)"], key="an_word")
    if word == "(type another)":
        word = c1.text_input("Another word", value="broadband", key="an_word_free").strip().lower()
    quarterly = c2.radio("Periods", ["Years", "Quarters"], horizontal=True, key="an_q") == "Quarters"
    if quarterly and not align.quarterly_dir().exists():
        st.info("Quarterly embeddings are not built. Run `python scripts/17_quarterly_w2v.py` and `18_align.py`.")
        return
    if word in analysis.WORD_NOTES:
        st.caption(analysis.WORD_NOTES[word])
    t = _shift(word, quarterly)
    if t["count"].eq(0).all():
        st.info(f"'{word}' is not in any {'quarterly' if quarterly else 'yearly'} vocabulary.")
        return
    fig = px.line(t, x="period", y=["cos_prev", "cos_first"], markers=True,
                  labels={"value": "cosine (aligned)", "period": "", "variable": ""})
    fig.for_each_trace(lambda tr: tr.update(name={"cos_prev": "vs previous period",
                                                  "cos_first": "vs first period"}[tr.name]))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis_range=[0, 1])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(t[t["count"] > 0].rename(columns={"count": "uses"}), hide_index=True, width="stretch",
                 column_config={"cos_prev": st.column_config.NumberColumn(format="%.2f"),
                                "cos_first": st.column_config.NumberColumn(format="%.2f")})
    if quarterly:
        st.caption("Quarterly spaces are trained on 663-3,601 bills each; rare words have noisy neighbors.")


def _industry_section(ind):
    st.markdown("#### 2. Text proximity between firms and linked legislators, by industry")
    st.caption("For each firm-year, the mean cosine between the firm's lobbying text and the bills of every "
               "legislator linked to it (a linked legislator sponsored or cosponsored a bill the firm named). "
               "Industries are SEC SIC groups; firms without an SEC match are 'Other / unknown'. "
               "Industries with fewer than 5 firms in a year are hidden.")
    metric = st.radio("Measure", ["ave_cosim", "wave_cosim", "legislators_median"], horizontal=True,
                      key="an_metric", format_func={"ave_cosim": "Mean cosine",
                                                    "wave_cosim": "Bill-weighted cosine",
                                                    "legislators_median": "Linked legislators (median)"}.get)
    piv = ind.pivot_table(index="industry", columns="year", values=metric)
    piv = piv.loc[piv.mean(axis=1).sort_values().index]
    fig = px.imshow(piv, aspect="auto", color_continuous_scale="Blues", labels=dict(color=metric))
    fig.update_layout(height=max(320, 22 * len(piv)), margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")


def _issue_section(iss):
    st.markdown("#### 3. What the sample firms lobbied on")
    years = list(load.YEARS)
    c1, c2 = st.columns(2)
    y0 = c1.selectbox("From", years, index=years.index(2019), key="an_y0")
    y1 = c2.selectbox("To", years, index=years.index(2020), key="an_y1")
    ch = analysis.issue_change(y0, y1, n=8).sort_values("change")
    fig = px.bar(ch, x="change", y="issue", orientation="h",
                 labels={"change": f"firms lobbying, {y1} minus {y0}", "issue": ""})
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"Bills named by the most sample firms in {y1}")
    tb = analysis.top_bills(y1, 10)
    tb["url"] = [load.bill_url(b) for b in tb.bill_id]
    st.dataframe(tb, hide_index=True, width="stretch",
                 column_config={"url": st.column_config.LinkColumn("Congress.gov", display_text="open")})


def _party_section(par, share):
    st.markdown("#### 4. Party of the linked legislators")
    st.caption("Mean cosine of firm-legislator links by the legislator's party. Link counts follow which party "
               "sponsors more of the bills firms name, so they shift with the House and Senate majority.")
    fig = px.line(par[par.party.isin(["Democrat", "Republican"])], x="year", y="mean_cos", color="party",
                  markers=True, color_discrete_map={"Democrat": "#3b6fb6", "Republican": "#c0392b"},
                  labels={"mean_cos": "mean cosine", "year": ""})
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(par, hide_index=True, width="stretch")
    r = analysis.correlation(share, "republican_share", "ave_cosim")
    st.caption(f"Across {len(share):,} firm-years, the correlation between the Republican share of a firm's "
               f"linked legislators and its mean cosine is {r:.2f}.")


def render_analysis():
    st.subheader("Analyses, 2017-2024")
    st.caption("Descriptive only. Cosine similarity measures how close texts are, not contact or influence.")
    ind, iss, par, share = _tables()
    _word_section()
    st.divider()
    _industry_section(ind)
    st.divider()
    _issue_section(iss)
    st.divider()
    _party_section(par, share)

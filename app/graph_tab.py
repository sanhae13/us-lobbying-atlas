"""Graph tab: connections around one firm, legislator, bill, issue code or policy area."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from legmap import graph, issue_map

KIND_STYLE = {  # color, size, symbol
    "firm": ("#d9822b", 14, "circle"),
    "legislator": ("#2b6cb0", 14, "circle"),
    "bill": ("#9aa5b1", 9, "square"),
    "issue": ("#38a169", 12, "diamond"),
    "area": ("#805ad5", 12, "diamond"),
}
KIND_LABEL = {"firm": "Firms", "legislator": "Legislators", "bill": "Bills",
              "issue": "Issue codes", "area": "Policy areas"}
PARTY_COLOR = {"Democrat": "#2b6cb0", "Republican": "#c53030", "Independent": "#6b46c1"}
REL_COLOR = {"lobbied": "#d9822b", "sponsored": "#4a90d9", "issue": "#38a169", "area": "#805ad5",
             "linked": "#a0aec0"}


@st.cache_data(show_spinner="Loading the graph...")
def _search(text: str):
    return graph.search(text, limit=200)[["node", "kind", "label"]]


@st.cache_data(show_spinner=False)
def _hood(center, depth, years, per_kind, rels):
    nd, e = graph.neighborhood(center, depth, years, per_kind, 150, rels)
    return graph.layout(nd, e), e


def _figure(nd: pd.DataFrame, e: pd.DataFrame, center: str) -> go.Figure:
    fig = go.Figure()
    pos = nd.set_index("node")[["x", "y"]]
    for rel, d in e.groupby("rel"):
        xs, ys = [], []
        for s, t in zip(d.src, d.dst):
            xs += [pos.x[s], pos.x[t], None]
            ys += [pos.y[s], pos.y[t], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=graph.REL_LABEL[rel], hoverinfo="skip",
                                 line=dict(width=1, color=REL_COLOR[rel]), opacity=0.45))
    for kind, d in nd.groupby("kind", sort=False):
        color, size, symbol = KIND_STYLE[kind]
        colors = d.group.map(PARTY_COLOR).fillna(color) if kind == "legislator" else color
        text = d.label.str.slice(0, 40).where(d.kind != "bill", d.label.str.split(":").str[0])
        text = text.where(d.hop <= 1, "")  # label only the center and its direct links; hover for the rest
        sizes = [size if h <= 1 else max(size - 5, 6) for h in d.hop]
        fig.add_trace(go.Scatter(
            x=d.x, y=d.y, mode="markers+text", name=KIND_LABEL[kind], text=text, textposition="top center",
            textfont=dict(size=9), customdata=d.node, hovertext=d.label.str.slice(0, 140) + "<br><i>" + d.group + "</i>",
            hovertemplate="%{hovertext}<extra></extra>",
            marker=dict(color=colors, size=sizes, symbol=symbol, line=dict(width=0.5, color="#222"))))
    c = nd[nd.node == center]
    fig.add_trace(go.Scatter(x=c.x, y=c.y, mode="markers", name="Center", customdata=c.node, hoverinfo="skip",
                             marker=dict(size=26, symbol="star", color="#f6e05e", line=dict(width=1, color="#000"))))
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=10, b=0), legend=dict(itemsizing="constant"),
                      xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="rgba(0,0,0,0)")
    return fig


def _set_center(node: str):
    st.session_state["graph_center"] = node


def _similar(center: str, year: int):
    """Same-year text-similar bills, firms and legislators (from the issue map), as three lists."""
    kind, key = center.split(":", 1)
    kind = {"leg": "legislator"}.get(kind, kind)
    if kind not in ("firm", "legislator", "bill"):
        return
    p = issue_map.points(year)
    hit = p.index[(p.kind == kind) & (p.id == key)]
    if not len(hit):
        st.caption(f"No {year} vector for this item, so no text-similarity lists for that year.")
        return
    st.markdown(f"**Most similar in {year} text** (300-d cosine, same year)")
    cols = st.columns(3)
    for col, k in zip(cols, ("bill", "firm", "legislator")):
        nb = issue_map.neighbors(year, int(hit[0]), 8, (k,))
        col.caption(KIND_LABEL[k])
        col.dataframe(nb[["cosine", "label"]], hide_index=True, width="stretch",
                      column_config={"label": st.column_config.TextColumn("Name", width="large")})


def render_graph(year: int):
    c1, c2 = st.columns([2, 3])
    text = c1.text_input("Search", value="", placeholder="Firm, legislator, bill number, issue code...",
                         key="graph_q")
    found = _search(text)
    pick = c2.selectbox("Center the graph on", found.node.tolist(), index=0 if len(found) == 1 and text else None, key=f"graph_pick_{text}",
                        format_func=lambda n: f"{found.set_index('node').label[n][:90]} ({found.set_index('node').kind[n]})",
                        placeholder=f"{len(found)} matches" if text else "Type above, or pick from the list")
    if pick is not None and st.session_state.get("graph_last_pick") != pick:
        st.session_state["graph_last_pick"] = pick
        _set_center(pick)
    center = st.session_state.get("graph_center")
    if center is None:
        st.info("Search for a firm, legislator, bill, issue code or policy area to draw its connections.")
        return

    o1, o2, o3, o4 = st.columns([1, 2, 1, 3])
    depth = o1.radio("Steps", [1, 2], horizontal=True, key="graph_depth")
    years = o2.slider("Years", 2017, 2024, (2017, 2024), key="graph_years")
    per_kind = o3.number_input("Per type", 3, 30, 10, key="graph_per_kind",
                               help="Strongest links kept per type at each step")
    rels = tuple(o4.multiselect("Links", list(graph.REL_LABEL), default=["lobbied", "sponsored", "issue", "linked"],
                                format_func=graph.REL_LABEL.get, key="graph_rels")) or tuple(graph.REL_LABEL)

    nd, e = _hood(center, depth, years, int(per_kind), rels)
    key = f"graph_chart_{center}_{depth}_{years}_{per_kind}_{'-'.join(rels)}"
    state = st.session_state.get(key)
    pts = (state or {}).get("selection", {}).get("points", []) if state else []
    if pts and pts[0].get("customdata"):
        clicked = pts[0]["customdata"]
        clicked = clicked[0] if isinstance(clicked, list) else clicked
        if clicked != center:
            _set_center(clicked)
            st.rerun()

    node = graph.nodes().loc[center]
    st.subheader(node.label[:200])
    st.caption(f"{node.kind.capitalize()} · {node.group}" + (f" · [Congress.gov]({node.url})" if node.url else ""))
    st.plotly_chart(_figure(nd, e, center), on_select="rerun", selection_mode="points", key=key,
                    width="stretch", config={"displaylogo": False})
    st.caption(f"{len(nd)} nodes, {len(e)} links. Click a node to re-center on it. Each type shows only its "
               "strongest links (by mentions, reports, or bills in common); 'linked via bills' joins a firm and a "
               "legislator who sponsored bills the firm lobbied on.")

    direct = e[(e.src == center) | (e.dst == center)].copy()
    if len(direct):
        direct["other"] = [d if s == center else s for s, d in zip(direct.src, direct.dst)]
        nn = graph.nodes()
        direct["name"] = nn.label.reindex(direct.other).to_numpy()
        direct["type"] = nn.kind.reindex(direct.other).to_numpy()
        direct["link"] = direct.rel.map(graph.REL_LABEL)
        with st.expander(f"Direct links shown ({len(direct)})", expanded=False):
            st.dataframe(direct[["type", "name", "link", "weight", "years", "detail"]], hide_index=True,
                         width="stretch", column_config={"detail": "issue codes / cosine"})

    _similar(center, year)

    with st.expander("How is this connected to...? (shortest chain through lobbied and sponsored bills)"):
        q = st.text_input("Other firm or legislator", key="path_q")
        if q:
            opts = graph.search(q, ("firm", "legislator"), 50)
            target = st.selectbox("Pick", opts.node.tolist(), index=0 if len(opts) == 1 else None, key=f"path_pick_{q}",
                                  format_func=lambda n: opts.set_index("node").label[n][:90])
            if target:
                path = graph.shortest_path(center, target)
                if path:
                    labels = [graph.nodes().label[n][:70] for n in path]
                    st.markdown(" → ".join(f"**{x}**" if i % 2 == 0 else x for i, x in enumerate(labels)))
                else:
                    st.info("No chain links these two through lobbied and sponsored bills in this sample.")

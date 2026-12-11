"""Issue-map tab: yearly 2D map of bills, firms and legislators.

Uses SVG scatter traces, not Scattergl: with WebGL traces a click fires but
Streamlit never receives a point selection.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from legmap import issue_map

KIND_LABEL = {"bill": "Bills", "firm": "Firms", "legislator": "Legislators"}
KIND_COLOR = {"bill": "#9aa5b1", "firm": "#d9822b", "legislator": "#2b6cb0"}
KIND_SIZE = {"bill": 4, "firm": 7, "legislator": 7}
PARTY_COLOR = {"Democrat": "#2b6cb0", "Republican": "#c53030", "Independent": "#6b46c1",
               "Libertarian": "#d69e2e", "Unknown": "#a0aec0"}
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
           "#bcbd22", "#17becf", "#393b79", "#ad494a", "#637939", "#8c6d31", "#7b4173", "#3182bd"]
COLOR_BY = {"Type": None, "Policy area (bills)": "bill", "Industry (firms)": "firm",
            "Party (legislators)": "legislator"}


@st.cache_data(show_spinner="Loading the map...")
def _points(year: int) -> pd.DataFrame:
    return issue_map.points(year)


@st.cache_data(show_spinner=False)
def _neighbors(year: int, row: int, k: int, kinds: tuple):
    return issue_map.neighbors(year, row, k, kinds)


def _figure(p: pd.DataFrame, shown: list[str], color_by: str | None, focus: int | None = None,
            near: pd.DataFrame | None = None, top_groups: int = 15) -> go.Figure:
    fig = go.Figure()
    p = p[p.kind.isin(shown)]
    if color_by is None:
        for kind in shown:
            d = p[p.kind == kind]
            fig.add_trace(_trace(d, KIND_LABEL[kind], KIND_COLOR[kind], KIND_SIZE[kind]))
    else:
        rest = p[p.kind != color_by]
        if len(rest):
            fig.add_trace(_trace(rest, "Other types", "#d5d9de", 3, opacity=0.35))
        d = p[p.kind == color_by]
        counts = d.group.value_counts()
        keep = list(counts.index[:top_groups])
        for i, g in enumerate(keep):
            color = PARTY_COLOR.get(g) if color_by == "legislator" else PALETTE[i % len(PALETTE)]
            fig.add_trace(_trace(d[d.group == g], f"{g} ({counts[g]:,})", color, KIND_SIZE[color_by] + 1))
        other = d[~d.group.isin(keep)]
        if len(other):
            fig.add_trace(_trace(other, f"Other ({len(other):,})", "#7f7f7f", KIND_SIZE[color_by]))
    if focus is not None:
        if near is not None and len(near):
            d = p.reindex(near["row"]).dropna(subset=["x"])
            fig.add_trace(go.Scatter(x=d.x, y=d.y, mode="markers", name="Nearest",
                                       marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(width=2, color="#f6e05e")),
                                       customdata=d.index.to_numpy(), text=d.label.str.slice(0, 120),
                                       hovertemplate="%{text}<extra>nearest</extra>"))
        f = p.loc[[focus]] if focus in p.index else None
        if f is not None:
            fig.add_trace(go.Scatter(x=f.x, y=f.y, mode="markers", name="Selected",
                                       marker=dict(size=18, symbol="star", color="#f6e05e", line=dict(width=1, color="#000")),
                                       customdata=f.index.to_numpy(), text=f.label.str.slice(0, 120),
                                       hovertemplate="%{text}<extra>selected</extra>"))
    fig.update_layout(height=680, margin=dict(l=0, r=0, t=10, b=0), legend=dict(itemsizing="constant"),
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      plot_bgcolor="rgba(0,0,0,0)")
    return fig


def _trace(d: pd.DataFrame, name: str, color: str, size: int, opacity: float = 0.8) -> go.Scatter:
    return go.Scatter(
        x=d.x, y=d.y, mode="markers", name=name,
        marker=dict(color=color, size=size, opacity=opacity, line=dict(width=0)),
        customdata=d.index.to_numpy(),
        text=d.label.str.slice(0, 120), hovertext=d.group,
        hovertemplate="%{text}<br><i>%{hovertext}</i><extra></extra>",
    )


def render_map(year: int):
    p = _points(year)
    c1, c2, c3 = st.columns([2, 2, 3])
    shown = c1.multiselect("Show", list(KIND_LABEL), default=list(KIND_LABEL),
                           format_func=KIND_LABEL.get, key="map_shown")
    color_by = COLOR_BY[c2.selectbox("Color by", list(COLOR_BY), key="map_color")]
    options = p.index[p.kind.isin(["firm", "legislator"])].tolist() + p.index[p.kind == "bill"].tolist()
    picked = c3.selectbox("Find a firm, legislator or bill", options, index=None,
                          format_func=lambda i: f"{p.label[i][:90]} ({p.kind[i]})",
                          placeholder="Type a name or bill number", key=f"map_find_{year}")

    if not shown:
        st.info("Pick at least one type to show.")
        return

    chart_key = f"map_{year}_{'-'.join(shown)}_{color_by}"
    clicked = st.session_state.get("map_clicked", {}).get(year)
    state = st.session_state.get(chart_key)
    pts = (state or {}).get("selection", {}).get("points", []) if state else []
    if pts and pts[0].get("customdata") is not None:
        cd = pts[0]["customdata"]
        clicked = int(cd[0] if isinstance(cd, list) else cd)
        st.session_state.setdefault("map_clicked", {})[year] = clicked
    if picked is not None and st.session_state.get("map_last_pick") != (year, picked):
        st.session_state["map_last_pick"] = (year, picked)
        clicked = int(picked)
        st.session_state.setdefault("map_clicked", {})[year] = clicked
    row = clicked

    k = int(st.columns([3, 1])[1].number_input("Nearest per type", 3, 30, 5, key="nb_k"))
    # Firms resemble each other more than they resemble bills, so a single mixed list fills up
    # with firms. Each type gets its own list instead.
    nb = (pd.concat([_neighbors(year, row, k, (kind,)) for kind in KIND_LABEL], ignore_index=True)
          if row is not None else None)

    st.plotly_chart(_figure(p, shown, color_by, row, nb), on_select="rerun", selection_mode="points",
                    key=chart_key, width="stretch", config={"scrollZoom": True, "displaylogo": False})
    st.caption(f"{year}: {(p.kind == 'bill').sum():,} bills, {(p.kind == 'firm').sum():,} firms, "
               f"{(p.kind == 'legislator').sum():,} legislators. Bills are laid out with UMAP; each firm and "
               "legislator sits at the centre of its 10 most similar bills. Map distance is only a rough "
               "guide: the neighbor list uses full 300-d similarity. Each year has its own layout, so don't "
               "compare positions across years.")

    if row is None:
        st.info("Click a point, or search above, to see its closest bills, firms and legislators.")
        return
    item = p.loc[row]
    st.subheader(item.label[:200])
    meta = f"{item.kind.capitalize()} · {item.group}"
    if item.kind != "bill" and item.detail:
        meta += f" · {item.detail}"
    st.caption(meta)
    if item.url:
        st.markdown(f"[Open on Congress.gov]({item.url})")
    if item.kind == "bill" and item.detail:
        with st.expander("CRS summary"):
            st.write(item.detail[:3000])

    for tab, kind in zip(st.tabs([f"Nearest {v.lower()}" for v in KIND_LABEL.values()]), KIND_LABEL):
        with tab:
            st.dataframe(nb[nb.kind == kind].drop(columns=["row", "kind"]), hide_index=True, width="stretch",
                         column_config={"url": st.column_config.LinkColumn("Link", display_text="open"),
                                        "label": st.column_config.TextColumn("Name", width="large")})

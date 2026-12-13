"""Knowledge graph over build/graph/{nodes,edges}.parquet (scripts/09_graph.py).

neighborhood() pulls the strongest connections around one node, one or two
steps out, with per-kind caps so the result stays drawable. shortest_path()
links two nodes through firms, bills and legislators only (issue codes and
policy areas are hubs that would connect everything to everything).
"""
from __future__ import annotations

from functools import cache

import networkx as nx
import numpy as np
import pandas as pd

from legmap import load

KINDS = ("firm", "legislator", "bill", "issue", "area")
REL_LABEL = {"lobbied": "lobbied on", "sponsored": "sponsored", "issue": "lobbied under",
             "area": "policy area", "linked": "linked via bills"}


def graph_dir():
    return load.data_dir().parent / "build" / "graph"


@cache
def nodes() -> pd.DataFrame:
    return pd.read_parquet(graph_dir() / "nodes.parquet").set_index("node", drop=False)


@cache
def edges() -> pd.DataFrame:
    return pd.read_parquet(graph_dir() / "edges.parquet")


@cache
def _incident() -> pd.DataFrame:
    """Every edge listed from both ends: node, other, rel, year, weight, detail."""
    e = edges()
    a = e.rename(columns={"src": "node", "dst": "other"})
    b = e.rename(columns={"dst": "node", "src": "other"})
    both = pd.concat([a, b], ignore_index=True)
    both["other_kind"] = both.other.str.split(":", n=1).str[0].map(
        {"firm": "firm", "leg": "legislator", "bill": "bill", "issue": "issue", "area": "area"})
    return both.sort_values("node").reset_index(drop=True)


@cache
def _offsets():
    inc = _incident()
    keys = inc.node.to_numpy()
    uniq, start = np.unique(keys, return_index=True)
    end = np.append(start[1:], len(keys))
    return dict(zip(uniq, zip(start, end)))


def incident(node: str, years: tuple[int, int] | None = None, rels: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Edges touching `node`, optionally limited to a year range and relation types.
    Edges without a year (bill -> policy area) are always kept."""
    se = _offsets().get(node)
    if se is None:
        return _incident().iloc[0:0]
    d = _incident().iloc[se[0]:se[1]]
    if years:
        d = d[d.year.isna() | d.year.between(*years)]
    if rels:
        d = d[d.rel.isin(rels)]
    return d


def _aggregate(d: pd.DataFrame) -> pd.DataFrame:
    """Collapse yearly rows of the same link into one, summing weight."""
    if d.empty:
        return d.assign(years="")
    g = d.groupby(["other", "rel", "other_kind"], as_index=False).agg(
        weight=("weight", "sum"), y0=("year", "min"), y1=("year", "max"), detail=("detail", "last"))
    g["years"] = [("" if pd.isna(a) else f"{a}" if a == b else f"{a}-{b}") for a, b in zip(g.y0, g.y1)]
    return g.drop(columns=["y0", "y1"])


def _strongest(d: pd.DataFrame) -> pd.DataFrame:
    """Strongest first: weight, then the cosine stored on firm-legislator links, then node id.
    Most firms have many legislators tied on weight at the per_kind cut-off (88% tie among 5+ at the
    10th place), so without the tie-break row order decided who was shown."""
    cos = pd.to_numeric(d.detail, errors="coerce").fillna(-2.0)
    return (d.assign(_cos=cos).sort_values(["weight", "_cos", "other"], ascending=[False, False, True],
                                           kind="stable").drop(columns="_cos"))


def neighborhood(center: str, depth: int = 1, years: tuple[int, int] | None = None,
                 per_kind: int = 12, max_nodes: int = 150, rels: tuple[str, ...] | None = None):
    """Nodes and edges within `depth` steps of `center`.

    At each step every frontier node keeps at most `per_kind` neighbors of each kind,
    strongest first (ties broken by vector cosine, then id, so the result is deterministic).
    The second step only expands firms, legislators and bills, so a policy area or issue code
    never pulls in thousands of bills.
    Returns (nodes frame with a `hop` column, edges frame src/dst/rel/weight/years/detail).
    """
    seen = {center: 0}
    out_edges = []
    frontier = [center]
    for hop in (1, 2)[:depth]:
        nxt = []
        for n in frontier:
            if hop == 2 and n.split(":", 1)[0] in ("issue", "area"):
                continue
            d = _aggregate(incident(n, years, rels))
            if d.empty:
                continue
            d = _strongest(d).groupby("other_kind", group_keys=False).head(per_kind)
            for r in d.itertuples(index=False):
                if r.other not in seen:
                    if len(seen) >= max_nodes:
                        continue
                    seen[r.other] = hop
                    nxt.append(r.other)
                out_edges.append((n, r.other, r.rel, r.weight, r.years, r.detail))
        frontier = nxt
    e = pd.DataFrame(out_edges, columns=["src", "dst", "rel", "weight", "years", "detail"])
    if not e.empty:
        key = e[["src", "dst"]].apply(lambda r: tuple(sorted(r)), axis=1)
        e = e.loc[~(key.duplicated() & e.rel.duplicated())].reset_index(drop=True)
    nd = nodes().reindex(list(seen)).assign(hop=list(seen.values()))
    return nd.reset_index(drop=True), e


@cache
def _path_graph() -> nx.Graph:
    e = edges()
    e = e[e.rel.isin(["lobbied", "sponsored"])]
    G = nx.Graph()
    G.add_edges_from(zip(e.src, e.dst))
    return G


def shortest_path(a: str, b: str) -> list[str]:
    """Shortest chain from a to b through firm-bill and legislator-bill links ([] if none)."""
    G = _path_graph()
    if a not in G or b not in G:
        return []
    try:
        return nx.shortest_path(G, a, b)
    except nx.NetworkXNoPath:
        return []


def search(text: str, kinds: tuple[str, ...] = KINDS, limit: int = 30) -> pd.DataFrame:
    """Nodes whose label contains `text` (case-insensitive), firms and legislators first."""
    n = nodes()
    n = n[n.kind.isin(kinds)]
    if text:
        n = n[n.label.str.contains(text, case=False, regex=False)]
    order = n.kind.map({k: i for i, k in enumerate(KINDS)})
    return n.assign(_o=order).sort_values(["_o", "label"]).drop(columns="_o").head(limit)


def layout(nd: pd.DataFrame, e: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """2D positions for a small subgraph (spring layout, center pinned at the origin)."""
    G = nx.Graph()
    G.add_nodes_from(nd.node)
    G.add_edges_from(zip(e.src, e.dst))
    center = nd.node.iloc[0]
    pos = nx.spring_layout(G, seed=seed, k=1.6 / max(len(G), 1) ** 0.5, iterations=80,
                           pos={center: (0.0, 0.0)}, fixed=[center])
    return nd.assign(x=[pos[n][0] for n in nd.node], y=[pos[n][1] for n in nd.node])

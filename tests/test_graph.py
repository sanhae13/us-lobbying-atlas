"""Checks for the knowledge-graph tables and legmap.graph."""
import pandas as pd
import pytest

from legmap import graph, load

pytestmark = pytest.mark.skipif(not (graph.graph_dir() / "edges.parquet").exists(),
                                reason="run scripts/09_graph.py first")


def test_tables():
    n, e = graph.nodes(), graph.edges()
    assert n.node.is_unique
    assert set(e.src) | set(e.dst) <= set(n.node)
    assert set(n.kind) == set(graph.KINDS)
    assert set(e.rel) == set(graph.REL_LABEL)
    assert not e.dst.str.contains("bill:h1-114").any()
    # every legislator linked to a sample firm has a name
    legs = n[n.kind == "legislator"]
    assert (legs.label != legs.node.str[4:]).all()


def test_counts_match_data():
    e = graph.edges()
    assert (e.rel == "sponsored").sum() == len(load.edges("legislator_bill"))
    assert (e.rel == "linked").sum() == len(load.edges("firm_legislator"))


def test_neighborhood_caps():
    firm = graph.search("VERTEX", ("firm",)).node.iloc[0]
    nd, e = graph.neighborhood(firm, depth=1, years=(2020, 2020), per_kind=5)
    assert nd.node.iloc[0] == firm and nd.hop.iloc[0] == 0
    assert nd[nd.hop == 1].groupby("kind").size().max() <= 5
    assert ((e.src == firm) | (e.dst == firm)).all()
    nd2, _ = graph.neighborhood(firm, depth=2, per_kind=8, max_nodes=60)
    assert len(nd2) <= 60 and nd2.hop.max() == 2


def test_area_not_expanded():
    area = graph.nodes().query("kind == 'area'").node.iloc[0]
    nd, _ = graph.neighborhood(area, depth=2, per_kind=5)
    assert nd[nd.hop == 1].kind.eq("bill").all()


def test_path():
    firm = graph.search("VERTEX", ("firm",)).node.iloc[0]
    leg = graph.search("Grassley", ("legislator",)).node.iloc[0]
    p = graph.shortest_path(firm, leg)
    assert p[0] == firm and p[-1] == leg and len(p) >= 3
    assert all(x.startswith("bill:") for x in p[1::2])


def test_strongest_breaks_ties_by_cosine():
    d = pd.DataFrame(dict(other=["leg:B", "leg:A", "leg:C", "bill:x"], weight=[2.0, 2.0, 3.0, 2.0],
                          detail=["0.10", "0.40", "0.05", "TAX"]))
    assert list(graph._strongest(d).other) == ["leg:C", "leg:A", "leg:B", "bill:x"]

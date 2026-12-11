"""Checks for the issue-map data (build/map_coords.parquet and legmap.issue_map)."""
import numpy as np
import pandas as pd
import pytest

from legmap import issue_map, load

pytestmark = pytest.mark.skipif(not issue_map.coords_path().exists(),
                                reason="run scripts/08_map_coords.py first")


def test_coords_cover_every_vector():
    c = pd.read_parquet(issue_map.coords_path())
    assert np.isfinite(c[["x", "y"]].to_numpy()).all()
    for kind, (df, _), key in [("bill", load.bill_vectors(), "bill_id"),
                               ("firm", load.firm_vectors(), "firm_id"),
                               ("legislator", load.legislator_vectors(), "bioguide_id")]:
        got = set(zip(c[c.kind == kind].id, c[c.kind == kind].year))
        assert got == set(zip(df[key], df.year)), kind


@pytest.mark.parametrize("year", [2017, 2022])
def test_points_labels(year):
    p = issue_map.points(year)
    assert p.label.notna().all() and (p.label.str.len() > 0).all()
    assert set(p.kind) == {"bill", "firm", "legislator"}
    assert (p[p.kind == "legislator"].group != "Unknown").mean() > 0.95


def test_neighbors():
    p = issue_map.points(2020)
    row = int(p.index[p.kind == "firm"][0])
    nb = issue_map.neighbors(2020, row, 10)
    assert len(nb) == 10 and row not in set(nb.row)
    assert nb.cosine.is_monotonic_decreasing
    only_bills = issue_map.neighbors(2020, row, 5, ("bill",))
    assert set(only_bills.kind) == {"bill"}


def test_industry():
    assert issue_map.industry(2834) == "Mfg: Chemicals & pharma"  # SIC pharmaceutical preparations
    assert issue_map.industry(6331) == "Finance & insurance"
    assert issue_map.industry(7372) == "Software & business services"
    assert issue_map.industry(None) == "Other / unknown"

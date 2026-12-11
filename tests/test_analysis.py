"""Procrustes alignment and the analysis tables."""
import numpy as np
import pytest

from legmap import align, analysis


def test_procrustes_recovers_rotation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 20))
    q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    r = align.procrustes(a, a @ q)
    assert np.allclose(r, q, atol=1e-6)
    assert np.allclose(r.T @ r, np.eye(20), atol=1e-6)


def test_rotations_cover_years():
    rot = align.rotations()
    for p in align.periods():
        assert rot[p].shape == (300, 300)
        assert np.allclose(rot[p].T @ rot[p], np.eye(300), atol=1e-3)
    assert np.allclose(rot[align.REFERENCE], np.eye(300), atol=1e-3)


def test_trajectory():
    t = align.trajectory("ukraine")
    assert list(t.period) == align.periods()
    assert (t["count"] > 0).all()
    assert t.cos_first.iloc[0] == pytest.approx(1.0, abs=1e-4)
    assert t.cos_prev.iloc[1:].between(-1, 1).all()
    assert "crimea" in t.neighbors.iloc[0] or "crimea" in t.neighbors.iloc[1]
    # alignment must do better than chance: the same word lines up across years
    assert t.cos_prev.iloc[1:].mean() > 0.3


@pytest.mark.skipif(not align.quarterly_dir().exists(), reason="quarterly embeddings not built")
def test_quarterly_trajectory():
    t = align.trajectory("pandemic", quarterly=True)
    assert len(t) == 24 and t["count"].sum() > 0


def test_analysis_tables():
    ind = analysis.proximity_by_industry()
    assert not ind.empty and (ind.firms >= 5).all()
    ch = analysis.issue_change(2019, 2020)
    assert "BUD" in set(ch.issue_code) or "HCR" in set(ch.issue_code)
    tb = analysis.top_bills(2020, 5)
    assert len(tb) == 5 and tb.title.notna().all()
    par = analysis.proximity_by_party()
    assert {"Democrat", "Republican"} <= set(par.party)
    assert par.mean_cos.between(-1, 1).all()

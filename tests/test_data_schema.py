"""Schema checks for data/: columns, keys, vector shape, joins between tables."""
import re

import numpy as np
import pytest

from legmap import load, vecs

BILL_ID = re.compile(r"^(hr|s|hres|sres|hjres|sjres|hconres|sconres)\d+-1\d\d$")


@pytest.mark.parametrize("year", load.YEARS)
def test_word_vectors(year):
    words, m = load.word_vectors(year)
    assert list(words.columns) == ["word", "count"]
    assert m.shape == (len(words), load.DIM)
    assert words.word.is_unique
    assert np.isfinite(m).all()


@pytest.mark.parametrize("fn,key", [(load.firm_vectors, "firm_id"),
                                    (load.legislator_vectors, "bioguide_id"),
                                    (load.bill_vectors, "bill_id")])
def test_entity_vectors(fn, key):
    df, m = fn()
    assert key in df.columns and "year" in df.columns
    assert m.shape == (len(df), load.DIM)
    assert set(df.year) <= set(load.YEARS)
    assert not df.duplicated([key, "year"]).any()
    assert (np.linalg.norm(m, axis=1) > 0).all()


def test_bill_ids():
    b = load.bills()
    assert b.bill_id.is_unique
    assert b.bill_id.str.match(BILL_ID).all()
    _, _ = load.bill_url(b.bill_id.iloc[0]), load.bill_url("hr41-115")
    assert load.bill_url("hr41-115") == "https://www.congress.gov/bill/115th-congress/house-bill/41"


def test_edges_join():
    firms = set(load.firms().firm_id)
    legs = set(load.legislators().bioguide_id)
    fb = load.edges("firm_bill")
    lb = load.edges("legislator_bill")
    fl = load.edges("firm_legislator")
    assert set(fb.firm_id) <= firms
    assert set(lb.bill_id) <= set(load.bills().bill_id)
    assert set(fl.firm_id) <= firms
    # bills and sponsors are 115th-118th Congress only (govinfo BILLSTATUS)
    assert set(fl.bioguide_id) <= legs | set(load.edges("legislator_bill_cosponsor").bioguide_id)
    assert fb.bill_id.str.match(BILL_ID).all()
    assert set(fb.bill_id) <= set(load.bills().bill_id)


def test_issue_codes():
    codes = set(load.issue_codes().code)
    used = set(load.lobbying_issues().issue_code.dropna())
    assert used <= codes


def test_no_orbis_columns():
    banned = {"zscore", "ebit", "bvdid", "gvkey", "total_asset", "market_cap"}
    for df in (load.firms(), load.bills(), load.lobbying_issues(), load.connectedness()):
        assert not banned & {c.lower() for c in df.columns}


def test_word_neighbors():
    words, m = load.word_vectors(2020)
    w = words.sort_values("count").word.iloc[-1]
    res = vecs.word_neighbors(words, m, w, 5)
    assert len(res) == 5 and w not in set(res.word)
    assert res.cosine.is_monotonic_decreasing
    assert vecs.word_neighbors(words, m, "zzznotaword").empty

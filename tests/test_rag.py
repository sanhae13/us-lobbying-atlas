"""RAG helpers. The search test needs the built index (scripts/10_rag_index.py)
and sentence-transformers, so it is skipped in CI."""
import importlib.util

import pandas as pd
import pytest

from legmap import rag


def test_tokenize_normalises_bill_numbers():
    assert "hr41" in rag.tokenize("H.R. 41 and the Act")
    assert "hr41" in rag.tokenize("hr41-115: Some title")
    assert "s2543" in rag.tokenize("S. 2543")
    assert "the" not in rag.tokenize("the bill")


def test_check_citations():
    text = ("Vertex lobbied on s2543-116 in 2020 [S1]. It was sponsored by Grassley [S2][S9]. "
            "This sentence has no citation and is long enough to be flagged by the check.")
    chk = rag.check_citations(text, n_sources=3)
    assert chk["cited"] == [1, 2]
    assert chk["unknown"] == [9]
    assert len(chk["uncited"]) == 1


def test_sources_numbering_and_prompt():
    hits = pd.DataFrame([dict(kind="bill", ref="hr41-115", year=2017, text="hr41-115: A bill", bill_ids="hr41-115")])
    facts = pd.DataFrame([dict(bill_id="hr41-115", title="A bill", sponsor="Rep. X", n_firms=0, firms="",
                               url="")])
    srcs = rag.sources(hits, facts)
    assert [s["sid"] for s in srcs] == ["S1", "S2"]
    p = rag.prompt("What is hr41?", srcs)
    assert "[S1] (bill, 2017)" in p and "[S2] (graph)" in p and p.endswith("Question: What is hr41?")


def test_answer_needs_a_key():
    with pytest.raises(ValueError):
        rag.answer("q", [], api_key="")


@pytest.mark.skipif(not rag.available() or importlib.util.find_spec("sentence_transformers") is None,
                    reason="search index not built")
def test_search_finds_known_bill():
    hits = rag.search("Star Rating for Biosimilars Act", k=5, kinds=("bill",))
    assert hits.text.head(2).str.contains("Star Rating for Biosimilars").all()
    hits = rag.search("S. 2543 prescription drug pricing", k=5, kinds=("bill",))  # bill number via BM25
    assert "s2543-116" in set(hits.ref)
    hits = rag.search("telehealth", k=10, years=(2020, 2020))
    assert len(hits) and hits.year.eq(2020).all()
    facts = rag.expand(hits)
    assert {"bill_id", "sponsor", "firms"} <= set(facts.columns)


def test_index_source_from_env(monkeypatch):
    monkeypatch.setenv("LEGMAP_INDEX_URL", " https://example.org/i.zip ")
    monkeypatch.setenv("LEGMAP_INDEX_SHA256", "ABC")
    assert rag.index_source() == ("https://example.org/i.zip", "abc")
    with pytest.raises(ValueError):
        rag.download_index("http://example.org/i.zip")

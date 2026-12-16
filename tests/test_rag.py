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


def test_bill_mentions_reads_congress():
    assert rag.bill_mentions("What is H.R. 2420 (2021) about?") == (["hr2420"], {117})
    assert rag.bill_mentions("hr41-115 and S. 2543 in the 116th Congress") == (["hr41", "s2543"], {115, 116})
    assert rag.bill_mentions("H.Res. 607") == (["hres607"], set())
    assert rag.bill_mentions("telehealth in 2020") == ([], {116})
    assert rag.congress_of_year(2023) == 118


def test_route_picks_the_congress(monkeypatch):
    docs = pd.DataFrame(dict(kind=["bill", "bill", "bill", "lobby"],
                             ref=["hr2420-115", "hr2420-117", "hr24-117", "F0001"]))
    monkeypatch.setattr(rag, "index", lambda: rag.Index(docs, None, None))
    rag._bill_keys.cache_clear()
    try:
        mask = docs.kind.eq("bill").to_numpy() | True
        assert rag.route("What is H.R. 2420 (2021) about?", mask) == [1]
        assert rag.route("What is H.R. 2420?", mask) == [1, 0]          # every Congress, newest first
        assert rag.route("H.R. 2420 in 2019", mask) == [1, 0]           # 116th has none: keep all
        assert rag.route("no bill here", mask) == []
        assert rag.route("H.R. 2420 (2021)", ~docs.ref.eq("hr2420-117").to_numpy()) == [0]  # filters apply
    finally:
        rag._bill_keys.cache_clear()


def test_citation_check_keeps_abbreviations_in_one_sentence():
    # Pasted from a real answer: the old splitter cut after "Sen.", "H.R." and "(S." and flagged the pieces.
    text = ("**AI bills from the 118th Congress named in the sources:**\n"
            "- s3205-118, Federal Artificial Intelligence Risk Management Act of 2023 (Sen. Moran) [S22]\n"
            "- Boeing monitored tax reform issues, including H.R. 1 [S11].\n"
            "These include the National AI Commission Act (H.R. 4223), the AI Labeling Act (S. 2691) and the "
            "AI Leadership to Enable Accountable Deployment Act (S. 2293) [S18].\n"
            "- **Travere Therapeutics**: its reports list H.R. 7078 and H.R. 7663 [S8][S12].\n"
            "Donald J. Trump is named in one resolution summary as the winner. [S10]\n"
            "This sentence has no citation at all and is long enough to be flagged. Short one.")
    chk = rag.check_citations(text, n_sources=30)
    assert chk["unknown"] == []
    assert chk["uncited"] == ["This sentence has no citation at all and is long enough to be flagged."]
    assert "Sen. Moran" in rag.sentences(text)[1]


def test_firm_key_drops_legal_suffixes():
    assert rag._firm_key("ABBVIE INC.") == "abbvie"
    assert rag._firm_key("THE BOEING COMPANY") == "boeing"
    assert rag._firm_key("JOHNSON & JOHNSON SERVICES INC") == "johnson & johnson"
    assert rag._firm_key("PALO ALTO NETWORKS, INC.") == "palo alto networks"
    assert rag._firm_key("INTUIT, INC. AND AFFILIATES (FORMERLY INTUIT, INC.)") == "intuit"


def test_needs_translation():
    assert rag.needs_translation("2018년 중국산 수입품 관세와 관련해 어떤 기업들이 로비했나요?")
    assert rag.needs_translation("H.R. 3에 로비한 기업은?")
    assert not rag.needs_translation("Which firms lobbied on tariffs on Chinese imports in 2018?")
    assert not rag.needs_translation("Did Nestlé or L'Oréal lobby on café tariffs?")


@pytest.mark.skipif(not rag.available(), reason="needs the built index")
def test_firm_mentions():
    assert rag.firm_mentions("What did AbbVie lobby for on drug pricing in 2019?") == ["ABBVIE INC."]
    assert rag.firm_mentions("Which firms lobbied on telehealth bills in 2020?") == []
    assert rag.firm_mentions("Did johnson & johnson lobby on telehealth?") == ["JOHNSON & JOHNSON SERVICES INC"]
    assert rag.firm_mentions("Bills on the Southern border sponsored by Rep. Kelly") == []

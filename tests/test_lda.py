"""Unit tests for the LDA text rules (legmap.lda) and the LDA-based data files."""
import pandas as pd

from legmap import lda, load


def test_congress_of():
    assert lda.congress_of(2017) == 115
    assert lda.congress_of(2018) == 115
    assert lda.congress_of(2022) == 117


def test_extract_bills_forms():
    text = ("H.R. 5376, Build Back Better Act; S. 1260; HR 3684; S.Con.Res. 14; "
            "H. J. Res. 7; S.Res.  42 and H.R.1319")
    got = set(lda.extract_bills(text, 2021))
    assert {"hr5376-117", "s1260-117", "hr3684-117", "sconres14-117", "hjres7-117",
            "sres42-117", "hr1319-117"} <= got


def test_extract_bills_rejects_non_bills():
    text = "Section 230 of the Communications Act; 26 U.S.C. 45; Sec. 101; P.L. 117-58; Title 5; s 12"
    assert lda.extract_bills(text, 2021) == []


def test_extract_bills_uses_filing_year():
    assert lda.extract_bills("H.R. 1", 2017) == ["hr1-115"]
    assert lda.extract_bills("H.R. 1", 2019) == ["hr1-116"]


def test_norm_name():
    assert lda.norm_name("Adobe Inc.") == lda.norm_name("ADOBE INC")
    assert lda.norm_name("Church & Dwight Co., Inc.") == lda.norm_name("CHURCH AND DWIGHT CO")
    assert lda.norm_name("Bank of America Corporation") == "BANK OF AMERICA"


def test_client_of():
    assert lda.norm_name(lda.client_of("Holland & Knight on behalf of Acme Widgets, Inc.")) == "ACME WIDGETS"


def test_tokens():
    t = lda.tokens("Issues related to the Build Back Better Act, H.R. 5376.")
    assert t == ["build", "back", "better"]  # "H.R." splits into one-letter tokens, which are dropped


def test_firm_files_consistent():
    firms = load.firms()
    assert firms.firm_id.is_unique and firms.firm_id.str.match(r"^F\d{4}$").all()
    ff = pd.read_csv(load.data_dir() / "lda" / "filing_firm.csv")
    assert set(ff.firm_id) == set(firms.firm_id)
    assert ff.filing_uuid.is_unique
    assert set(load.connectedness().firm_id) <= set(firms.firm_id)


def test_resolve_congress():
    bills = {"s3548-116": "coronavirus aid, relief, and economic security act", "s3548-117": "a bill to designate a post office"}
    assert lda.resolve_congress("s3548-117", "S. 3548, the Coronavirus Aid, Relief, and Economic Security Act", bills) == "s3548-116"
    assert lda.resolve_congress("s3548-117", "S. 3548", bills) == "s3548-117"
    assert lda.resolve_congress("hr9-117", "H.R. 9", bills) is None

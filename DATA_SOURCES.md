# Data sources

All files in `data/` are derived; no raw text corpora or licensed data are included.

| Source | Used for | Notes |
| --- | --- | --- |
| [govinfo.gov bulk BILLS](https://www.govinfo.gov/bulkdata/BILLS) (115th-117th Congress via the 2025 project; 117th 2nd session and 118th Congress downloaded 2026-12-12, introduced versions) | Word2Vec training text, bill vectors | Public domain. Raw XML not included. 2023-24 texts are tokenized by `scripts/23_tokenize_bills.py`, checked against the 2025 tokens for 2022 (5,236 of 5,238 bills identical). |
| [govinfo.gov bulk BILLSTATUS](https://www.govinfo.gov/bulkdata/BILLSTATUS) (115th-117th Congress accessed 2026-12-10; 118th accessed 2026-12-12) | bill titles, policy areas, latest actions, introduction dates, sponsors, cosponsors, CRS summaries | Public domain. Raw XML not included. |
| [govinfo.gov bulk BILLSUM](https://www.govinfo.gov/bulkdata/BILLSUM) (118th Congress, accessed 2026-12-12) | CRS summaries for 118th bills whose BILLSTATUS record has none (82 bills) | Public domain. |
| [Congress.gov](https://www.congress.gov/) member lists | legislator names, party, state, chamber (115th-117th) | Public domain. |
| [unitedstates/congress-legislators](https://github.com/unitedstates/congress-legislators) (accessed 2026-12-12) | 118th Congress member list (`data/meta/legislators.csv`, voting members); names, party and state of 151 sponsors, cosponsors and non-voting delegates missing from the member lists (`data/meta/legislators_other.csv`) | Public domain (CC0). |
| [LDA.gov REST API](https://lda.gov/api/) — filings and issue-code constants (2017-22 accessed 2026-12-09 to 2026-12-10; 2023 and 2024 filings, 95,314 and 96,965, accessed 2026-12-12) | firms, lobbying descriptions, issue codes, firm-bill links, firm vectors | Public records under the Lobbying Disclosure Act. Collected with `scripts/lda_fetch.py` and `scripts/21_lda_fetch_years.py`. Only filings of the existing 1,156 sample firms are kept (matched by LDA client id or exact normalised name). Senate Office of Public Records cannot vouch for the data or analyses derived from these data after the data have been retrieved from LDA.gov. |
| [SEC EDGAR](https://www.sec.gov/edgar) — company tickers, CIK lookup, submissions (accessed 2026-12-10); exchange ticker list `company_tickers_exchange.json` (accessed 2026-12-12) | CIK, ticker and SIC industry code per firm; the exchange list was used only to count possible new firms for 2023-24 (none were added) | Public domain. Matched by normalised company name. The exchange list is a 2026 snapshot, not a 2023-24 one. |

## Licensing status

Code is MIT (see `LICENSE`). Data in `data/` is derived from public-domain and public-record sources (govinfo, Congress.gov, LDA.gov, SEC EDGAR) and is released under CC BY 4.0.

The firm sample (which LDA clients were collected) follows the original course project's
list of lobbying public companies; firm ids, names, links and texts all come from LDA.gov.

## Not included

- **Firm financials.** The original paper measured financial distress with the Altman Z''-score, calculated from Orbis (Bureau van Dijk) accounting data. Orbis is licensed, so neither the raw data nor the scores are redistributed here.
- Bill full text, Congressional Record text and the raw lobbying report files. Bill full text can be read on Congress.gov from the `bill_id` (e.g. `hr41-115` → H.R. 41, 115th Congress).

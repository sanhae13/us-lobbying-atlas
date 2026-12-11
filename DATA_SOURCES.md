# Data sources

All files in `data/` are derived; no raw text corpora or licensed data are included.

| Source | Used for | Notes |
| --- | --- | --- |
| [govinfo.gov bulk BILLS](https://www.govinfo.gov/bulkdata/BILLS) (115th-117th Congress, introduced versions) | Word2Vec training text, bill vectors | Public domain. Raw XML not included. |
| [govinfo.gov bulk BILLSTATUS](https://www.govinfo.gov/bulkdata/BILLSTATUS) (115th-117th Congress, accessed 2026-12-10) | bill titles, policy areas, latest actions, sponsors, cosponsors, CRS summaries | Public domain. Raw XML not included. |
| [Congress.gov](https://www.congress.gov/) member lists | legislator names, party, state, chamber (115th-117th) | Public domain. |
| [unitedstates/congress-legislators](https://github.com/unitedstates/congress-legislators) | names, party and state of 150 sponsors and cosponsors missing from the member lists (`data/meta/legislators_other.csv`) | Public domain (CC0). |
| [LDA.gov REST API](https://lda.gov/api/) — filings and issue-code constants (accessed 2026-12-09 to 2026-12-10) | firms, lobbying descriptions, issue codes, firm-bill links, firm vectors | Public records under the Lobbying Disclosure Act. Collected with `scripts/lda_fetch.py`. Senate Office of Public Records cannot vouch for the data or analyses derived from these data after the data have been retrieved from LDA.gov. |
| [SEC EDGAR](https://www.sec.gov/edgar) — company tickers, CIK lookup, submissions (accessed 2026-12-10) | CIK, ticker and SIC industry code per firm | Public domain. Matched by normalised company name. |

## Licensing status

Code is MIT (see `LICENSE`). Data in `data/` is derived from public-domain and public-record sources (govinfo, Congress.gov, LDA.gov, SEC EDGAR) and is released under CC BY 4.0.

The firm sample (which LDA clients were collected) follows the original course project's
list of lobbying public companies; firm ids, names, links and texts all come from LDA.gov.

## Not included

- **Firm financials.** The original paper measured financial distress with the Altman Z''-score, calculated from Orbis (Bureau van Dijk) accounting data. Orbis is licensed, so neither the raw data nor the scores are redistributed here.
- Bill full text, Congressional Record text and the raw lobbying report files. Bill full text can be read on Congress.gov from the `bill_id` (e.g. `hr41-115` → H.R. 41, 115th Congress).

# Data files

Every file in `data/`, with row counts and what each column means. Sources and licensing are in [DATA_SOURCES.md](../DATA_SOURCES.md).

| Path | Rows | What it is |
| --- | --- | --- |
| `data/embeddings/w2v_bill_{2017..2024}.parquet` | 13-19k words each | Word2Vec (skip-gram, 300d, window 10, min_count 5) trained on that year's bill texts (2017-22 from the 2025 project, 2023-24 trained here by `scripts/26` with the same settings). `word`, `count`, `vector` |
| `data/embeddings/quarterly/w2v_bill_{year}q{1..4}.parquet` | 2.5-6k words each | 32 quarterly Word2Vec models trained here with the same settings (`scripts/17`, `scripts/26`); words used 30+ times in the quarter |
| `data/embeddings/alignment.npz` | 40 | Orthogonal 300x300 rotations mapping each year and quarter onto the 2022 space (`scripts/18`, `scripts/26`, `legmap.align`) |
| `data/vectors/firm_year.parquet` | 6,132 | Firm-year vector: mean word vector (that year's bill model) of the firm's LDA lobbying descriptions and issue-code names |
| `data/vectors/legislator_year.parquet` | 4,349 | Legislator-year vector: mean word vector of the H.R./S. bills they sponsored or cosponsored that year (voting members; `scripts/28`, see [docs/analysis.md](analysis.md) on the 2025 bill-lookup fix) |
| `data/vectors/bill.parquet` | 56,269 | Bill vector: mean word vector of the bill text (H.R. and S. bills) |
| `data/meta/firms.csv` | 1,156 | Firms: `firm_id` (our id), name, filings, years. LDA client records grouped by name (`scripts/12`) |
| `data/meta/firm_sec.csv` | 1,156 | SEC EDGAR match per firm: CIK, ticker, SIC code (1,032 matched, 980 with SIC) |
| `data/meta/legislators.csv` | 2,266 | Voting members by Congress (115th-118th): bioguide id, name, party, state, chamber |
| `data/meta/bills.parquet` | 67,300 | Bills and resolutions of the 115th-118th Congress (govinfo BILLSTATUS): title, policy area, latest action, sponsor, CRS summary |
| `data/meta/issue_codes.csv` | 79 | LDA general issue codes |
| `data/lda/filings.parquet` | 66,210 | LDA filings of these firms, 2017-2024: registrant, client, period, amount (no lobbyist names) |
| `data/lda/activities.parquet` | 164,250 | One row per lobbying activity: issue code and description |
| `data/lda/activity_bills.csv` | 134,587 | Bill numbers found in activity descriptions (`legmap.lda.extract_bills`) |
| `data/lda/client_firm.csv`, `filing_firm.csv` | 4,198 / 66,210 | LDA client record → `firm_id` (with the grouping rule), filing → `firm_id` |
| `data/text/lobbying_issues.parquet` | 81,336 | Lobbying descriptions per firm-year-issue code, de-duplicated (for RAG) |
| `data/graph/edges_firm_bill.csv` | 35,273 | firm → bill (lobbied on), with issue codes |
| `data/graph/edges_legislator_bill.csv` | 67,289 | legislator → bill (sponsored) |
| `data/graph/edges_legislator_bill_cosponsor.csv` | 807,442 | legislator → bill (cosponsored, withdrawn ones removed) |
| `data/graph/edges_firm_legislator.csv` | 521,697 | firm — legislator in a year, `n_bills` = bills the firm lobbied on that the member sponsored or cosponsored |
| `data/analysis/firm_legislator_cosine.parquet` | 521,697 | the same edges with cosine similarity of the two vectors |
| `data/analysis/firm_year_connectedness.csv` | 3,331 | firm-year average and bill-weighted average similarity to connected legislators |

Vectors are stored as `fixed_size_list<float16>[300]`. Vectors live in yearly spaces:
compare a firm, legislator and bill only within the same year.

```python
import numpy as np, pyarrow.parquet as pq
t = pq.read_table("data/vectors/firm_year.parquet")
V = np.stack(t.column("vector").to_numpy(zero_copy_only=False)).astype("float32")
```

Keys: `firm_id` (`F0001`…, assigned in `scripts/12_lda_firms.py`), `bioguide_id` (Congress member id),
`bill_id` (`{type}{number}-{congress}`, e.g. `hr41-115`).

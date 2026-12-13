# US Lobbying Atlas (2017-2024)

[한국어](README.ko.md)

Word-embedding issue map, knowledge graph and retrieval data built from U.S. bill texts
(115th-118th Congress) and corporate lobbying disclosures. Firms, legislators and bills
are placed in the same yearly word-vector space, so you can see which policy issues a
firm's lobbying sits close to, and which legislators it is tied to.

Derived from a 2025 course project ("Lobbying for Connection"). Only processed,
embedded outputs are published here; see `DATA_SOURCES.md`.

## Data

| Path | Rows | What it is |
| --- | --- | --- |
| `data/embeddings/w2v_bill_{2017..2024}.parquet` | 13-19k words each | Word2Vec (skip-gram, 300d, window 10, min_count 5) trained on that year's bill texts (2017-22 from the 2025 project, 2023-24 trained here by `scripts/26` with the same settings). `word`, `count`, `vector` |
| `data/embeddings/quarterly/w2v_bill_{year}q{1..4}.parquet` | 2.5-6k words each | 32 quarterly Word2Vec models trained here with the same settings (`scripts/17`, `scripts/26`); words used 30+ times in the quarter |
| `data/embeddings/alignment.npz` | 40 | Orthogonal 300x300 rotations mapping each year and quarter onto the 2022 space (`scripts/18`, `scripts/26`, `legmap.align`) |
| `data/vectors/firm_year.parquet` | 6,132 | Firm-year vector: mean word vector (that year's bill model) of the firm's LDA lobbying descriptions and issue-code names |
| `data/vectors/legislator_year.parquet` | 4,349 | Legislator-year vector: mean word vector of the H.R./S. bills they sponsored or cosponsored that year (voting members; `scripts/28`, see `docs/analysis.md` on the 2025 bill-lookup fix) |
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

## Run the app

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

the **Issue map** tab shows each year's bills, firms and legislators on one 2D map
(colour by type, policy area, industry or party; click or search an item to list its nearest
bills, firms and legislators by 300-d cosine). The **Graph** tab draws the links around any
firm, legislator, bill, issue code or policy area (one or two steps, filtered by year and link
type; click a node to re-center), lists the most similar items by text, and finds the shortest
chain between two firms or legislators through lobbied and sponsored bills. The **Ask** tab
answers questions from bill summaries, lobbying descriptions and graph links, citing each
source as [S#] (see below). The **Words** tab lists a word's nearest words in a year or quarter.
The **Analysis** tab shows four descriptive analyses (event words over time, proximity by
industry, issues lobbied on, party of linked legislators); see `docs/analysis.md` and `notebooks/`.

Map coordinates are prebuilt in `build/map_coords.parquet`. To rebuild them:
`pip install umap-learn` then `python scripts/08_map_coords.py --out .`. Bills are laid out with
UMAP; each firm and legislator is placed at the centre of its 10 most similar bills, after
removing each type's mean vector (`legmap.vecs.center_by_kind`).
The knowledge graph is prebuilt in `build/graph/` (`nodes.parquet`, `edges.parquet`). To rebuild it:
`python scripts/09_graph.py --out . --legislators raw/congress_legislators`, after downloading
`legislators-current.csv` and `legislators-historical.csv` from
[unitedstates/congress-legislators](https://github.com/unitedstates/congress-legislators) into that folder.
They fill in 151 sponsors, cosponsors and non-voting delegates who are missing from `data/meta/legislators.csv`
(written to `data/meta/legislators_other.csv`).
The **Ask** tab needs a local search index (about 140 MB, not in git):

```
pip install -r requirements-rag.txt
python scripts/10_rag_index.py --out .     # 30-60 min on a laptop CPU, no API calls
```

It embeds about 150,000 documents (bill title + CRS summary, split into chunks; lobbying
issue descriptions) with `BAAI/bge-small-en-v1.5` and searches them two ways, by meaning
(cosine of embeddings) and by keyword (BM25), merging the two rankings with reciprocal rank
fusion. For the bills it finds, it adds the sponsor and the lobbying firms from the graph.
To get a written answer, each user enters their own Claude API key in the tab; the app never
reads a key from `.env`, environment variables or a local login, and the key is not saved.
Without a key the tab shows the sources only. A question costs roughly $0.03 with
Claude Sonnet 5.5 or $0.002 with Claude Haiku 5.5.

Instead of building it, you can point the app at a prebuilt index zip with the environment
variables `LEGMAP_INDEX_URL` and `LEGMAP_INDEX_SHA256`; it is downloaded on first use. With
`fastembed` installed the app embeds queries without PyTorch. See `docs/DEPLOY.md`.

Tests: `pip install -r requirements-dev.txt; pytest`.

## Rebuild

Steps 02, 03, 05 and 07 read the original project folder (yearly Word2Vec models, bill
texts, legislator vectors). Steps 11-16 rebuild everything else from public sources:

```
python scripts/lda_fetch.py ...                       # LDA.gov filings -> raw/lda/ (see the script)
python scripts/11_lda_parse.py --out .                # filings, activities, issue codes
python scripts/12_lda_firms.py --out .                # firm ids
python scripts/15_bills_govinfo.py --out .            # bills, sponsors, cosponsors (raw/govinfo/BILLSTATUS-*.zip)
python scripts/13_lda_links.py --out .                # bill numbers in lobbying text, firm-bill links
python scripts/14_sec_sic.py --out .                  # SEC CIK/SIC; needs SEC_USER_AGENT="name email" in .env
python scripts/16_lda_vectors.py --src <original folder> --out .   # firm vectors, firm-legislator links, cosine
python scripts/17_quarterly_w2v.py --src <original folder> --out .   # 24 quarterly models (about 4 min)
python scripts/18_align.py --out .                    # Procrustes rotations
python scripts/19_notebooks.py                        # run notebooks/ (requirements-dev.txt)
python scripts/07_verify.py --src <original folder> --out .
```

2023-2024 (118th Congress) are added by steps 20-29 from public downloads kept in the
git-ignored `source/118/` folder:

```
python scripts/20_fetch_118.py --root .               # govinfo BILLS/BILLSTATUS/BILLSUM, SEC list, congress-legislators
python scripts/21_lda_fetch_years.py --root . --years 2023 2024   # LDA.gov filings (about 9 h anonymous)
python scripts/22_match_firms_118.py --root .         # 2023-24 filings of the existing firms
python scripts/23_tokenize_bills.py --zips "source/118/govinfo/BILLS-118-*.zip" \
  --billstatus source/118/govinfo/BILLSTATUS-118-hr.zip source/118/govinfo/BILLSTATUS-118-s.zip \
  --years 2023,2024 --out source/118/tokens_118.parquet   # the 2025 tokenizer (checked by step 24)
python scripts/25_link_118.py                          # lobbying text, bill references, sponsors, firm-legislator links
python scripts/26_models_118.py                        # 2023-24 yearly + quarterly Word2Vec, rotations onto 2022
python scripts/27_vectors_118.py                       # firm, legislator, bill vectors, cosine, connectedness
python scripts/28_legislators_corrected.py             # 2017-22 legislator vectors with the congress-aware bill lookup
python scripts/29_merge_118.py --out .                 # write all of it into data/
```

`CLEANUP_LOG.md` records what each step read, wrote and dropped.

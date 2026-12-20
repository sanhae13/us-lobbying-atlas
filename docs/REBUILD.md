# Rebuilding the data

You do not need this to use the app or the data: everything it needs is committed. These steps record how `data/` and `build/` were made.

## Map coordinates and graph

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

The Ask tab's search index: `pip install -r requirements-rag.txt`, then `python scripts/10_rag_index.py --out .` (see [DEPLOY.md](DEPLOY.md) to package it as a release).

## Data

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

[`CLEANUP_LOG.md`](../CLEANUP_LOG.md) records what each step read, wrote and dropped.

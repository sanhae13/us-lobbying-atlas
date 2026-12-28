# US Lobbying Atlas (2017-2024)

**[Open the atlas](https://lobby-atlas.xsellem.com/)** · [한국어](README.ko.md)

Which policy issues does a company's lobbying sit close to, and which members of Congress
work on the same bills? This atlas puts **U.S. bills, lobbying firms and legislators on one
map per year** (2017-2024, 115th-118th Congress) and links them in a knowledge graph, so you
can browse those questions instead of reading thousands of filings.

Everything is built from public records: bill texts and bill status from govinfo, lobbying
disclosures from LDA.gov, member lists from Congress, and industry codes from SEC EDGAR.

## What it does

### Issue map: where a firm's lobbying sits among that year's bills

![Issue map, 2020, colored by policy area, zoomed in on Boeing and its nearest neighbors](docs/screenshots/issue_map.jpg)

Each dot is a bill, a firm or a legislator, placed by the words in its text. Bills on the same
topic cluster together (international affairs in purple, defense in orange above). Pick any
firm, legislator or bill and the map marks its nearest neighbors and lists the closest bills,
firms and legislators. In 2020, Boeing's lobbying text sits next to the defense authorization
act and Indo-Pacific security bills, and its nearest firms are Textron, Lockheed Martin and
Huntington Ingalls.

### Links: who is connected to whom, through which bills

![Links of Lockheed Martin over two steps: bills lobbied on, issue codes and linked legislators](docs/screenshots/graph.jpg)

The Links view is a knowledge graph. Center it on a firm, legislator, bill, issue code or policy area to see its links:
bills a firm lobbied on, the issue codes it reported, members who sponsored those bills, and
the bills each member sponsored. Expand one or two steps, filter by year and link type, click
a node to move to it, or find the shortest chain between two firms or legislators.

### Other views

| View | What you can do |
| --- | --- |
| **Words** | See a word's nearest words in a year or a quarter, e.g. how *pandemic* moves from *influenza, ebola* to *covid* in 2020 |
| **Ask** | Ask a question in plain English; the app finds bill summaries, lobbying descriptions and graph links and answers with numbered sources. Without an API key it shows the sources only |
| **Analysis** | Four short analyses: how event words change, text proximity by industry, issues firms lobbied on each year, party of linked legislators ([summary](docs/analysis.md)) |
| **About** | Counts of what is in the data, how links are made, and how well the Ask search finds the right sources |

## What you can learn from it

- **What a company lobbied on, and when.** For example, firms piling onto the CARES Act in
  2020 (234 sample firms named it) or the Inflation Reduction Act in 2022.
- **Which legislators work on the same bills a firm lobbies on**, and how close their bill
  texts are to the firm's lobbying text.
- **Which firms lobby alike.** Firms near each other on the map write about the same issues,
  often within one industry.
- **How the language of Congress shifts with events**: *ukraine* goes from *crimea, minsk* to
  *invasion, unprovoked* in 2022; *semiconductor* picks up *reshoring, chips* in 2020.
- **Where issues moved year to year**: trade and tariffs in 2018, appropriations, health and
  disaster relief in 2020.

> **What the links do not mean.** A link or a high similarity is not evidence of contact,
> coordination or influence between a firm and a legislator. It shows that their texts deal
> with the same bills and words. The firm sample (1,156 mostly listed companies) is not all
> lobbying clients.

## How it works

1. **Word vectors per year.** A Word2Vec model (300 dimensions) is trained on each year's bill
   texts, plus one per quarter.
2. **One vector per item.** A bill is the average word vector of its text; a firm, the average
   of its lobbying descriptions that year; a legislator, the average of the bills they
   sponsored or cosponsored that year. Similarity is the cosine of two vectors.
3. **Links.** A firm is linked to a bill when its lobbying report names the bill, and to a
   legislator when that member sponsored or cosponsored such a bill.
4. **Map and search.** Bills are laid out in 2D with UMAP; firms and legislators sit at the
   centre of their 10 most similar bills. The Ask view searches about 150,000 bill-summary and
   lobbying passages by meaning and by keyword, then asks Claude to answer from them.

Each year has its own space, so compare items only within the same year.

## Use it

The quickest way is the [live site](https://lobby-atlas.xsellem.com/). It runs in your browser, so there is
nothing to install. To build the same site on your computer:

```bash
sh web/build.sh                          # two to five minutes, about 220 MB
python -m http.server 8123 -d web/site   # http://localhost:8123
```

To get written answers in the Ask view, paste your own Claude API key. It goes from your browser
straight to Anthropic and is never saved. An answer costs about $0.02 with Claude Sonnet 5.5 or
$0.001 with Claude Haiku 5.5. To host your own copy, see [docs/DEPLOY.md](docs/DEPLOY.md).

### The older Python app

The first version was a Streamlit app. It still runs locally and needs Python 3.11 or newer.

**1. Install**

```bash
git clone https://github.com/sanhae13/us-lobbying-atlas.git
cd us-lobbying-atlas
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Start**

```bash
streamlit run app/streamlit_app.py
```

The map, graph, words, analysis and data tabs work right away; their data is in the
repository.

**3. Optional: the Ask tab**

The Ask tab needs a search index (about 120 MB). The easiest way is to let the app download
the prebuilt one:

```bash
pip install -r app/requirements.txt
export LEGMAP_INDEX_URL=https://github.com/sanhae13/us-lobbying-atlas/releases/download/rag-index-v2/rag-index-v2.zip
export LEGMAP_INDEX_SHA256=b0abb3a35536ce46771056719992d361b4aed99858419e945e88b8a39b6c2bdb
streamlit run app/streamlit_app.py
```

On Windows PowerShell, use `$env:LEGMAP_INDEX_URL="..."` instead of `export`. You can also
build the index yourself (`pip install -r requirements-rag.txt`, then
`python scripts/10_rag_index.py --out .`, 30-60 minutes on a laptop CPU).

This app also takes your own Claude API key, for that session only.

## Data

All files in `data/` are derived from public records; raw texts are not included
([sources](DATA_SOURCES.md)).

| What | Size | Files |
| --- | --- | --- |
| Bills of the 115th-118th Congress: title, policy area, sponsor, CRS summary | 67,300 | `data/meta/bills.parquet` |
| Firms (lobbying clients, with SEC industry codes) | 1,156 | `data/meta/firms.csv`, `firm_sec.csv` |
| Legislators (voting members, with party and state) | 2,266 | `data/meta/legislators.csv` |
| Lobbying filings and activities, 2017-2024 | 66,210 filings / 164,250 activities | `data/lda/` |
| Vectors: bills, firm-years, legislator-years | 56,269 / 6,132 / 4,349 | `data/vectors/` |
| Word2Vec models: 8 yearly, 32 quarterly, with alignment | 40 | `data/embeddings/` |
| Graph links: firm-bill, legislator-bill, firm-legislator | 35k / 875k / 522k | `data/graph/` |

Keys: `firm_id` (e.g. `F0187`), `bioguide_id` (member of Congress), `bill_id`
(`{type}{number}-{congress}`, e.g. `hr748-116`). Vectors are 300-d float16. The full file
list with columns and notes is in [docs/DATA.md](docs/DATA.md).

```python
import numpy as np, pyarrow.parquet as pq
t = pq.read_table("data/vectors/firm_year.parquet")
V = np.stack(t.column("vector").to_numpy(zero_copy_only=False)).astype("float32")
```

## Repository

| Folder | Contents |
| --- | --- |
| `web/` | The site: pages, and the build that cuts the data into small files |
| `app/` | The older Streamlit app |
| `src/legmap/` | Library: loading, vectors, map, graph, search, analyses |
| `data/`, `build/` | Published data; prebuilt map coordinates and graph |
| `scripts/` | Numbered build steps ([how to rebuild](docs/REBUILD.md)) |
| `notebooks/`, `docs/` | Analysis notebooks, analysis summary, retrieval evaluation, deployment |
| `tests/` | `pip install -r requirements-dev.txt`, then `pytest` |

## Background

This started as an individual research project in 2025 on firms' lobbying and their ties to
legislators. The atlas publishes the text and network parts of that work and extends them to
2024; it also corrects how the 2025 code looked up legislators' bills for 2019-2022
([details](docs/analysis.md#5-2023-2024-and-a-correction-to-the-2025-legislator-vectors)).
Firm financial data from the original study is licensed and not included.

## Citation

If you use this data or app, please cite it with [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button gives APA and BibTeX).

## License

Code: [MIT](LICENSE). Data in `data/`: CC BY 4.0. Lobbying data comes from LDA.gov; the
Senate Office of Public Records cannot vouch for data or analyses derived from it.

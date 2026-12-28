# Deploying the site (Cloudflare Pages)

The site in `web/site/` has no server. `web/build.sh` cuts the repository's data into small files
and the visitor's browser does the rest: it draws the map, follows the links, searches the text
and, with the visitor's own key, asks Claude directly.

## Settings

| Pages setting | Value |
| --- | --- |
| Production branch | `main` |
| Framework preset | None |
| Build command | `sh web/build.sh` |
| Build output directory | `web/site` |

Create it as a **Pages** project connected to Git, not as a Worker. No environment variables or
secrets are needed. Every push to `main` builds and publishes again; other branches get a preview
address.

The build downloads three files that are not in git, each pinned by its sha256 in `web/fetch.py`:
the search index (a release of this repository, see below), the query encoder
(bge-small-en-v1.5, int8 ONNX, from Hugging Face) and onnxruntime-web (from npm).
If a download fails the build fails, and the site stays on its last version.

## Run it on your computer

```
sh web/build.sh                          # web/site/data/, about 220 MB, two to five minutes
python -m http.server 8123 -d web/site   # http://localhost:8123
```

## How it fits in a browser

| File in `web/` | What it does |
| --- | --- |
| `export.py` | Writes `site/data/<version>/`. The version is a hash of the content, so files are cached for good |
| `search_index.py` | Compresses the sentence vectors from 115 MB to 14 MB (product quantization) and cuts the keyword index into 512 files, of which a question loads only those of its words |
| `site/js/map.js`, `words.js`, `graph-view.js`, `ask.js`, `analysis.js`, `about.js` | The views |
| `site/js/graph.js`, `search.js`, `ask-text.js` | The same rules as `legmap.graph` and `legmap.rag`; `tests/test_web.py` compares them |
| `site/js/encoder.js` | Worker that turns a question into a vector. The first question downloads about 60 MB, after that the browser keeps it |
| `site/_headers` | Security and caching rules read by Pages |
| `stamp.py` | On Cloudflare, copies the code to `site/app/<hash>/` and points `index.html` there, so that nobody gets a new page with an old stylesheet |

On the 172 questions of [retrieval_eval.md](retrieval_eval.md) and the 2017-2024 index, the site's
search finds a correct document in the top 5 for 0.78 of the known-item questions and in the top 20
for 0.90 (group average). The uncompressed search scores 0.79 and 0.91.

A visitor's API key is held only in the open page and sent only to `api.anthropic.com`. The
Content-Security-Policy in `_headers` lets the page connect to nothing else.

## Search index release

```
python scripts/10_rag_index.py --out .          # build/rag/ (30-60 min, once)
python scripts/10_rag_index.py --out . --pack --version v2   # dist/rag-index-v2.zip and its sha256
gh release create rag-index-v2 dist/rag-index-v2.zip --title "Search index v2 (2017-2024)" --notes "..."
```

The release must be in a public repository so that a build can download it without a token. After
publishing a new one, change its address and sha256 in `web/fetch.py`.
`rag-index-v1` (2017-2022) stays published for older deployments; v2 adds 2023-2024. Each
version gets a new tag, so an app pinned to an older URL keeps working until its secrets change.

## The older app on Streamlit Community Cloud

1. On share.streamlit.io, choose **Create app**, then the repository, branch `main` and
   main file `app/streamlit_app.py`.
2. Under **Advanced settings**, pick Python 3.11 and paste into **Secrets**:

   ```toml
   LEGMAP_INDEX_URL = "https://github.com/<owner>/<repo>/releases/download/rag-index-v2/rag-index-v2.zip"
   LEGMAP_INDEX_SHA256 = "<sha256 printed by --pack>"
   ```

   Top-level secrets are passed to the app as environment variables. Do **not** add a Claude
   API key: each visitor types their own key in the Ask tab, and the app never reads one from
   secrets or the environment.
3. Deploy. Streamlit installs `app/requirements.txt`, which runs the query encoder with
   fastembed (ONNX) instead of PyTorch. The first Ask on a fresh container downloads the index
   (about 120 MB) and builds the keyword index (a few seconds).

Memory: the Ask tab uses about 1 GB once the index is loaded (dense vectors, BM25, encoder).
If the container runs out of memory, the other tabs still work; restart the app from the
Streamlit dashboard.

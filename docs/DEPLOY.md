# Deploying the app (Streamlit Community Cloud)

The app runs from the repository as it is: `data/` and `build/` (map coordinates, graph) are
committed. Only the Ask tab's search index (about 140 MB; 120 MB zipped) is not in git; the app downloads it
from a GitHub release on first use.

## 1. Search index release

```
python scripts/10_rag_index.py --out .          # build/rag/ (30-60 min, once)
python scripts/10_rag_index.py --out . --pack --version v2   # dist/rag-index-v2.zip and its sha256
gh release create rag-index-v2 dist/rag-index-v2.zip --title "Search index v2 (2017-2024)" --notes "..."
```

The release must be in a public repository for the app to download it without a token.
`rag-index-v1` (2017-2022) stays published for older deployments; v2 adds 2023-2024. Each
version gets a new tag, so an app pinned to an older URL keeps working until its secrets change.

## 2. Streamlit Community Cloud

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

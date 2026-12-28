"""Download the three large files the site needs and this repository does not hold.

  search index   the GitHub release the Streamlit app also used (scripts/10_rag_index.py --pack)
  encoder        bge-small-en-v1.5, int8 ONNX: turns a question into a vector in the visitor's browser
  onnxruntime    the WebAssembly runtime that runs the encoder

Every file is pinned by sha256 and kept in build/web_cache/, so a second build downloads nothing.
"""
from __future__ import annotations

import hashlib
import io
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "build" / "web_cache"
MAX_ASSET = 24 * 2**20  # Cloudflare Pages refuses files over 25 MiB

INDEX = ("https://github.com/sanhae13/us-lobbying-atlas/releases/download/rag-index-v2/rag-index-v2.zip",
         "b0abb3a35536ce46771056719992d361b4aed99858419e945e88b8a39b6c2bdb")
_HF = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/ea104dacec62c0de699686887e3f920caeb4f3e3/"
ENCODER = (_HF + "onnx/model_int8.onnx", "bf64d05457cb391fa88d045faf5927a15ea36d96228ddf23ea970087afdc1197")
VOCAB = (_HF + "vocab.txt", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3")
RUNTIME = ("https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz",
           "bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c")
RUNTIME_FILES = ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")


def fetch(url: str, sha256: str, tries: int = 4) -> bytes:
    path = CACHE / f"{sha256[:12]}-{url.rsplit('/', 1)[1]}"
    if path.exists():
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() == sha256:
            return blob
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:  # noqa: S310 (fixed https URLs)
                blob = r.read()
            break
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(5 * 2**i)
    got = hashlib.sha256(blob).hexdigest()
    if got != sha256:
        raise ValueError(f"{url} does not match its checksum: {got}")
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return blob


def search_index() -> dict[str, io.BytesIO]:
    with zipfile.ZipFile(io.BytesIO(fetch(*INDEX))) as z:
        return {n: io.BytesIO(z.read(n)) for n in ("docs.parquet", "dense.npy")}


def write_model(out: Path) -> dict:
    """Encoder (split under the Pages file limit), its vocabulary and the runtime. Returns sizes for the loader."""
    out.mkdir(parents=True, exist_ok=True)
    model = fetch(*ENCODER)
    parts = [model[i:i + MAX_ASSET] for i in range(0, len(model), MAX_ASSET)]
    for i, p in enumerate(parts):
        (out / f"encoder.{i}.bin").write_bytes(p)
    (out / "vocab.txt").write_bytes(fetch(*VOCAB))
    with tarfile.open(fileobj=io.BytesIO(fetch(*RUNTIME)), mode="r:gz") as t:
        for name in RUNTIME_FILES:
            (out / name).write_bytes(t.extractfile(f"package/dist/{name}").read())
    return {"parts": [len(p) for p in parts], "runtime": (out / RUNTIME_FILES[2]).stat().st_size}

"""The static site must behave like legmap: same text rules, same links, same search results.

The first test needs only node. The second needs the site's data (sh web/build.sh) and is skipped without it.
"""
import functools
import http.server
import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from legmap import graph, load, rag

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "web" / "site"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
QUESTIONS = [json.loads(line)["q"] for line in open(ROOT / "eval" / "queries.jsonl", encoding="utf-8")]
EXTRA = ["hr41-115 and S. 2543 in the 116th Congress", "H.Res. 607, congress 117", "What did AbbVie and Johnson & Johnson lobby on in 2019?",
         "Target and Visa", "a target for visa rules", "Boeing's lobbying in 2020", "2691) and S.J.Res. 12"]
ANSWERS = ["Vertex lobbied on s2543-116 in 2020 [S1]. It was sponsored by Grassley [S2][S9]. "
           "This sentence has no citation and is long enough to be flagged by the check.",
           "**AI bills from the 118th Congress named here:**\n- s3205-118, a bill on artificial intelligence by (Sen. Moran) [S2]\n"
           "1. H.R. 1 and the U.S. Senate version (S. 2691) are both about the same subject. [S3]"]


def run(given: dict, address: str = "") -> dict:
    r = subprocess.run(["node", str(ROOT / "tests" / "web_check.mjs"), address], input=json.dumps(given).encode(),
                       capture_output=True, check=False)
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    return json.loads(r.stdout)


def test_text_rules_match(monkeypatch):
    from web.export import fnv
    firms = load.firms().name.tolist()
    texts = QUESTIONS + EXTRA
    monkeypatch.setattr(rag, "index", lambda: rag.Index(pd.DataFrame({"firm": firms}), None, None))
    rag._firm_keys.cache_clear()
    try:
        got = run({"texts": texts, "firms": firms, "answers": ANSWERS})
        assert got["tokens"] == [rag.tokenize(t) for t in texts]
        assert got["bills"] == [[b, sorted(c)] for b, c in map(rag.bill_mentions, texts)]
        assert got["keys"] == [rag._firm_key(f) for f in firms]
        assert got["firms"] == [sorted(rag.firm_mentions(t)) for t in texts]
        assert got["hashes"] == [fnv(f) for f in firms]
        for mine, text in zip(got["checks"], ANSWERS):
            theirs = rag.check_citations(text, 3)
            assert sorted(mine["cited"]) == theirs["cited"] and mine["unknown"] == theirs["unknown"]
            assert mine["uncited"] == theirs["uncited"]
    finally:
        rag._firm_keys.cache_clear()


def test_quantized_scores_stay_close():
    from web.search_index import quantize
    x = np.random.default_rng(1).normal(size=(1500, 384)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    codes, books = quantize(x, rounds=4)
    back = np.concatenate([books[m][codes[:, m]] for m in range(books.shape[0])], axis=1)
    assert (back * x).sum(1).mean() > 0.8


@pytest.fixture
def address():
    if not (SITE / "data" / "version.json").exists():
        pytest.skip("the site's data is not built")
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(quiet, directory=str(SITE)))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/"
    s.shutdown()


def test_links_match(address):
    firms = [f"firm:{f}" for f in load.firms().firm_id[::60]]
    legs = [n for n in graph.nodes().index if n.startswith("leg:")][::80]
    centers = [(c, d, y, k) for c in firms + legs + ["bill:hr748-116", "bill:hr1-115"] for d, y, k in ((1, (2017, 2024), 10), (1, (2019, 2020), 5), (2, (2020, 2020), 5))]
    pairs = [(a, b) for a in firms[:6] for b in legs[:6]]
    name = lambda n: n.replace("leg:", "legislator:")  # noqa: E731
    got = run({"centers": [[name(c), d, y, k] for c, d, y, k in centers], "pairs": [[name(a), name(b)] for a, b in pairs],
               "questions": [["telehealth", None]]}, address)
    rels = ("lobbied", "sponsored", "issue", "linked")
    same = []
    for (c, d, y, k), (nodes, _) in zip(centers, got["hoods"]):
        nd, _ = graph.neighborhood(c, d, y, k, 150, rels)
        same.append(sorted(map(name, nd.node)) == nodes)
    # Over several years the cosine that breaks ties comes from whichever year pandas put last, so a few differ
    assert np.mean(same) > 0.8, np.mean(same)
    one_year = [s for s, (c, d, y, k) in zip(same, centers) if y == (2020, 2020)]
    assert all(one_year)
    assert got["paths"] == [len(graph.shortest_path(a, b)) for a, b in pairs]


@pytest.mark.skipif(not rag.available(), reason="search index not built")
def test_keyword_search_matches(address):
    qs = QUESTIONS[::12] + EXTRA[:3]
    got = run({"centers": [], "pairs": [], "questions": [[q, None] for q in qs]}, address)["found"]
    ix = rag.index()
    for q, mine in zip(qs, got):
        scores = np.asarray(ix.bm25.get_scores(rag.tokenize(q)))
        named = set(rag.route(q, np.ones(len(ix.docs), bool)))
        firms = set(rag.firm_mentions(q))
        rest = [i for i in mine if i not in named and ix.docs.firm.iat[i] not in firms]
        assert (np.diff(scores[rest]) < 1e-3).all(), q  # best first by rank_bm25's own scores
        if rest and not firms:
            assert scores[rest[0]] > np.sort(np.delete(scores, list(named)))[-1] - 1e-3, q


def test_stamp_moves_code_to_a_content_address(tmp_path):
    from web.stamp import stamp
    for name in ("index.html", "style.css", "js", "vendor"):
        src = ROOT / "web/site" / name
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, tmp_path / name)
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    first = stamp(tmp_path)
    for link in re.findall(r'(?:href|src)="(app/[^"]+)"', (tmp_path / "index.html").read_text(encoding="utf-8")):
        assert link.startswith(f"app/{first}/") and (tmp_path / link).is_file()
    (tmp_path / "index.html").write_text(page, encoding="utf-8")
    (tmp_path / "style.css").write_text("body{}")
    assert stamp(tmp_path) != first

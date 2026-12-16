"""Question answering over bills and lobbying text (the Ask tab).

Pipeline
  1. search()  two rankings of the documents built by scripts/10_rag_index.py:
               dense (bge-small sentence embeddings, cosine) and keyword (BM25),
               merged by reciprocal rank fusion: score = sum 1 / (RRF_K + rank).
               Optional year range, document kind and issue-code filters.
  2. expand()  for the bills found, add their sponsor and the firms that
               lobbied on them from the knowledge graph (build/graph/).
  3. answer()  send the numbered sources to Claude, which must cite [S#] after
               every sentence; check_citations() flags sentences without a
               valid citation.

Step 3 uses the API key the person types into the app; without one the app
shows steps 1-2 only.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from legmap import graph, load

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge retrieval prompt
RRF_K = 60
POOL = 200  # candidates taken from each ranking before fusion
# Prebuilt index (docs.parquet, dense.npy, meta.json) zipped by `scripts/10_rag_index.py --pack`
# and attached to a GitHub release, so a deployed app does not have to build it. The download
# URL and its sha256 come from the environment (or Streamlit secrets): LEGMAP_INDEX_URL, LEGMAP_INDEX_SHA256.
INDEX_ENV = ("LEGMAP_INDEX_URL", "LEGMAP_INDEX_SHA256")
MODELS = {"Claude Sonnet 5.5": "claude-sonnet-5-5", "Claude Haiku 5.5 (cheaper)": "claude-haiku-5-5"}


def rag_dir(root: Path | None = None) -> Path:
    if root is None:
        root = Path(__file__).resolve().parents[2]
    return Path(root) / "build" / "rag"


def available() -> bool:
    d = rag_dir()
    return (d / "docs.parquet").exists() and (d / "dense.npy").exists()


def index_source() -> tuple[str, str]:
    """(url, sha256) of the prebuilt index from environment variables; empty strings if not set."""
    return os.environ.get(INDEX_ENV[0], "").strip(), os.environ.get(INDEX_ENV[1], "").strip().lower()


def download_index(url: str, sha256: str = "") -> Path:
    """Fetch the prebuilt index zip (about 92 MB) into build/rag/."""
    if not url.startswith("https://"):
        raise ValueError("index URL must be https")
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 (fixed https URL)
        blob = r.read()
    if sha256 and hashlib.sha256(blob).hexdigest() != sha256:
        raise ValueError("downloaded index does not match its checksum")
    d = rag_dir()
    d.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in ("docs.parquet", "dense.npy", "meta.json"):
            (d / name).write_bytes(z.read(name))
    index.cache_clear()
    return d


# ---- keyword normalisation: "H.R. 41" and "hr41-115" both become the token hr41
_BILL_REF = re.compile(
    r"\b(h\.?\s?r|s|h\.?\s?res|s\.?\s?res|h\.?\s?j\.?\s?res|s\.?\s?j\.?\s?res|"
    r"h\.?\s?con\.?\s?res|s\.?\s?con\.?\s?res)\.?\s?(\d+)\b", re.I)
_TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the this to was "
                 "were which with what who whom how did do does".split())


def _bill_token(m: re.Match) -> str:
    return re.sub(r"[.\s]", "", m.group(1)).lower() + m.group(2)


def tokenize(text: str) -> list[str]:
    text = _BILL_REF.sub(_bill_token, text)
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


@dataclass
class Index:
    docs: pd.DataFrame
    dense: np.ndarray
    bm25: object


@lru_cache(maxsize=1)
def index() -> Index:
    from rank_bm25 import BM25Okapi
    d = rag_dir()
    docs = pd.read_parquet(d / "docs.parquet")
    dense = np.load(d / "dense.npy").astype(np.float32)
    bm25 = BM25Okapi([tokenize(t) for t in docs.text])
    return Index(docs, dense, bm25)


@lru_cache(maxsize=1)
def _encoder():
    """fastembed (ONNX, no torch) when installed, as in the deployed app; else sentence-transformers.
    Both run the same bge-small weights: query vectors agree to cosine 0.99999."""
    try:
        from fastembed import TextEmbedding
        m = TextEmbedding(EMBED_MODEL)
        return lambda text: np.asarray(next(iter(m.embed([text]))), dtype=np.float32)
    except ImportError:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(EMBED_MODEL, device="cpu")
        return lambda text: m.encode([text])[0].astype(np.float32)


def embed_query(q: str) -> np.ndarray:
    v = _encoder()(QUERY_PREFIX + q)
    return v / np.linalg.norm(v)


def _ranks(scores: np.ndarray, mask: np.ndarray, pool: int) -> dict[int, int]:
    s = np.where(mask, scores, -np.inf)
    top = np.argpartition(-s, min(pool, len(s) - 1))[:pool]
    top = top[np.isfinite(s[top])]
    top = top[np.argsort(-s[top])]
    return {int(i): r for r, i in enumerate(top, 1)}


# ---- bill-number routing: a bill named in the question goes straight to the top.
# The same number exists in every Congress (H.R. 2420 of the 115th, 116th, 117th) and the documents do not
# carry the year, so hybrid search alone ranked the right bill first for 13% of such questions
# (docs/retrieval_eval.md). A year (2021), "117th Congress" or a "-117" suffix picks the Congress.
_YEAR = re.compile(r"\b(20[0-3]\d)\b")
_CONGRESS = re.compile(r"\b(1[01]\d)(?:st|nd|rd|th)?\s+congress\b|\bcongress\s+(1[01]\d)\b", re.I)
_SUFFIX = re.compile(r"\s*-\s*(1[01]\d)\b")
ROUTE_MAX = 6  # at most this many routed documents, so ordinary results keep most of the k slots


def congress_of_year(year: int) -> int:
    return (year - 1789) // 2 + 1


def bill_mentions(q: str) -> tuple[list[str], set[int]]:
    """Bill-number tokens in q (hr41, s2543) and the Congresses q points to (empty = any)."""
    toks, cong = [], set()
    for m in _BILL_REF.finditer(q):
        toks.append(_bill_token(m))
        suf = _SUFFIX.match(q, m.end())
        if suf:
            cong.add(int(suf.group(1)))
    cong |= {congress_of_year(int(y)) for y in _YEAR.findall(q)}
    cong |= {int(a or b) for a, b in _CONGRESS.findall(q)}
    return list(dict.fromkeys(toks)), cong


@lru_cache(maxsize=1)
def _bill_keys() -> tuple[np.ndarray, np.ndarray]:
    """Per document: bill-number token ("hr41") and Congress (115), empty / 0 for lobbying docs."""
    ref = index().docs.ref.where(index().docs.kind == "bill", "")
    parts = ref.str.rsplit("-", n=1)
    return parts.str[0].fillna("").to_numpy(), pd.to_numeric(parts.str[1], errors="coerce").fillna(0).astype(int).to_numpy()


def route(q: str, mask: np.ndarray) -> list[int]:
    """Indices of documents of the bills named in q, newest Congress first. A Congress named in q narrows
    the match when one of the bills exists in it; otherwise every Congress is kept."""
    toks, cong = bill_mentions(q)
    if not toks:
        return []
    num, cg = _bill_keys()
    idx = np.flatnonzero(np.isin(num, toks) & mask)
    if cong and np.isin(cg[idx], list(cong)).any():
        idx = idx[np.isin(cg[idx], list(cong))]
    idx = idx[np.argsort(-cg[idx], kind="stable")]
    return [int(i) for i in idx[:ROUTE_MAX]]


# ---- firm routing: a firm named in the question gets its own documents.
# Without it a firm with dozens of reports a year (AbbVie filed 58 in 2019) was represented by the two that
# ranked best overall, and the answer could claim the firm never named a bill that its other reports do name.
FIRM_MAX = 8  # at most this many documents of named firms, picked by the usual hybrid score
_SUFFIX_WORDS = frozenset("inc incorporated corp corporation co company companies llc lp plc ltd limited holdings "
                          "holding group the and of services sa nv ag de".split())
# One-word firm names that are also everyday words or members' surnames ("Southern border", "Rep. Kelly"):
# these firms are found by their longer name only.
_AMBIGUOUS = frozenset("apache ball bed block bowman carrier delta enact fox global harrison ignite kelly kirby lindsay "
                       "liquidity marcus mosaic news oasis orion post premier republic rev sleep southern stem stride "
                       "triumph universal williams".split())


def _firm_key(name: str) -> str:
    """'ABBVIE INC.' -> 'abbvie', 'THE BOEING COMPANY' -> 'boeing', 'JOHNSON & JOHNSON SERVICES INC' ->
    'johnson & johnson'. Text in brackets ('(FORMERLY ...)') and after a comma is dropped."""
    name = re.sub(r"\(.*?\)|,.*$", " ", name.lower())
    words = [w for w in re.findall(r"[a-z0-9&'.-]+", name)]
    while words and words[-1].strip(".") in _SUFFIX_WORDS:
        words.pop()
    while words and words[0] == "the":
        words.pop(0)
    return " ".join(words).strip(" .")


@lru_cache(maxsize=1)
def _firm_keys() -> dict[str, str]:
    """Matching key -> firm name as stored on the documents. Keys shorter than 3 letters are left out."""
    names = index().docs.firm.dropna().unique()
    keys = {}
    for n in names:
        k = _firm_key(n)
        if len(k.replace(" ", "")) >= 3 and k not in _AMBIGUOUS:
            keys.setdefault(k, n)
    return keys


def firm_mentions(q: str) -> list[str]:
    """Firm names (as stored) that q names. A one-word name must be written with a capital letter
    ("Visa", "Target"), so ordinary words do not match; longer names match in any case."""
    out = []
    low = q.lower()
    for key, name in _firm_keys().items():
        m = re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", low)
        if not m:
            continue
        if " " not in key and not q[m.start()].isupper():
            continue
        out.append(name)
    # "Johnson & Johnson" also contains "Johnson": keep only names not inside a longer match
    keys = {n: _firm_key(n) for n in out}
    return [n for n in out if not any(keys[n] != keys[o] and keys[n] in keys[o] for o in out)]


def search(q: str, k: int = 20, years: tuple[int, int] | None = None,
           kinds: tuple[str, ...] = ("bill", "lobby"), issue: str | None = None,
           per_ref: int = 2) -> pd.DataFrame:
    """Top-k documents for question q (hybrid dense + BM25, fused by RRF).
    Bills named by number come first (route()); per_ref caps how many chunks of the same
    bill or firm come back."""
    ix = index()
    docs = ix.docs
    mask = docs.kind.isin(kinds).to_numpy().copy()
    if years:
        mask &= docs.year.between(*years).to_numpy()
    if issue:
        mask &= ((docs.issue == issue) | (docs.kind == "bill")).to_numpy()
    if not mask.any():
        return docs.iloc[0:0].assign(score=[], dense_rank=[], bm25_rank=[], routed=[])
    qv = embed_query(q)
    dr = _ranks(ix.dense @ qv, mask, POOL)
    toks = tokenize(q)
    br = _ranks(np.asarray(ix.bm25.get_scores(toks)), mask, POOL) if toks else {}
    fused = {i: 1 / (RRF_K + dr.get(i, 10**9)) + 1 / (RRF_K + br.get(i, 10**9)) for i in set(dr) | set(br)}
    routed = route(q, mask)
    firms = firm_mentions(q)
    if firms:
        fmask = mask & docs.firm.isin(firms).to_numpy()
        asked = {y for y in map(int, _YEAR.findall(q)) if 2000 <= y <= 2100}
        if asked and (fmask & docs.year.isin(asked).to_numpy()).any():
            fmask &= docs.year.isin(asked).to_numpy()  # "AbbVie ... in 2019": that year's reports
        fdr = _ranks(ix.dense @ qv, fmask, FIRM_MAX * 4)
        fbr = _ranks(np.asarray(ix.bm25.get_scores(toks)), fmask, FIRM_MAX * 4) if toks else {}
        ffused = {i: 1 / (RRF_K + fdr.get(i, 10**9)) + 1 / (RRF_K + fbr.get(i, 10**9)) for i in set(fdr) | set(fbr)}
        routed += [i for i in sorted(ffused, key=ffused.get, reverse=True) if i not in set(routed)][:FIRM_MAX]
    for i in routed:  # above any fused score (at most 2 / (RRF_K + 1))
        fused[i] = 1.0
    order = routed + [i for i in sorted(fused, key=fused.get, reverse=True) if i not in set(routed)]
    out = docs.iloc[order].assign(score=[fused[i] for i in order],
                                  dense_rank=[dr.get(i) for i in order],
                                  bm25_rank=[br.get(i) for i in order],
                                  routed=[i in set(routed) for i in order])
    # per_ref caps chunks of one bill or firm per year; routed documents (named bills, named firms) are exempt
    out = out[out.routed | (out.groupby(["kind", "ref", "year"]).cumcount() < per_ref)]
    return out.head(k).reset_index(drop=True)


def expand(hits: pd.DataFrame, years: tuple[int, int] | None = None, max_firms: int = 8,
           max_bills: int = 12) -> pd.DataFrame:
    """Graph facts for the bills among the hits: sponsor and the firms that lobbied on it."""
    nodes = graph.nodes()
    ids = list(dict.fromkeys(b for s in hits.bill_ids for b in s.split(",") if b))[:max_bills]
    rows = []
    for b in ids:
        node = f"bill:{b}"
        if node not in nodes.index:
            continue
        inc = graph.incident(node)
        sp = inc[inc.rel == "sponsored"]
        lob = inc[inc.rel == "lobbied"]
        if years:
            lob = lob[lob.year.between(*years)]
        firms = (lob.groupby("other").agg(weight=("weight", "sum"), years=("year", lambda y: sorted(set(y))))
                 .sort_values("weight", ascending=False))
        rows.append(dict(
            bill_id=b, title=nodes.label[node],
            sponsor=", ".join(nodes.label[o] for o in sp.other) or "",
            n_firms=len(firms),
            firms="; ".join(f"{nodes.label[o]} ({', '.join(str(int(y)) for y in r.years)})"
                            for o, r in firms.head(max_firms).iterrows()),
            url=load.bill_url(b)))
    return pd.DataFrame(rows, columns=["bill_id", "title", "sponsor", "n_firms", "firms", "url"])


# ---- generation

SYSTEM = """You answer questions about U.S. bills (115th-118th Congress) and corporate lobbying \
reports filed in 2017-2024, using only the numbered sources given to you.

Rules:
- Use only facts stated in the sources. If they do not answer the question, say so plainly.
- End every sentence that states a fact with the source numbers it relies on, like [S3] or [S2][S7].
- Name bills by their id as written in the sources (for example hr41-115).
- The sources are a sample: about 1,150 firms (mostly large listed companies), not all lobbying. Do not describe totals as \
complete counts.
- The sources are the top search results, not every document. When something is not in them, say the sources shown do \
not mention it; never conclude that it does not exist or that a firm did not lobby on it.
- Answer in the language of the question. Be concise: a short paragraph or a few bullets."""


def sources(hits: pd.DataFrame, facts: pd.DataFrame) -> list[dict]:
    """Numbered sources: retrieved documents first, then graph facts."""
    out = []
    for r in hits.itertuples():
        out.append(dict(kind=r.kind, ref=r.ref, year=int(r.year), text=r.text, bill_ids=r.bill_ids))
    for r in facts.itertuples():
        txt = f"Knowledge graph, {r.bill_id} ({r.title}). Sponsor: {r.sponsor or 'unknown'}. "
        txt += (f"Firms in the sample that lobbied on it: {r.firms}"
                + (f" and {r.n_firms - 8} more." if r.n_firms > 8 else ".")) if r.n_firms else "No firm in the sample lobbied on it."
        out.append(dict(kind="graph", ref=r.bill_id, year=None, text=txt, bill_ids=r.bill_id))
    for i, s in enumerate(out, 1):
        s["sid"] = f"S{i}"
    return out


def prompt(question: str, srcs: list[dict]) -> str:
    body = "\n\n".join(f"[{s['sid']}] ({s['kind']}{', ' + str(s['year']) if s['year'] else ''}) {s['text']}"
                       for s in srcs)
    return f"<sources>\n{body}\n</sources>\n\nQuestion: {question}"


_CITE = re.compile(r"\[S(\d+)\]")
# A sentence ends at . ! ? followed by a space and a capital letter, quote, bracket or bold marker, unless the
# word before the stop is an abbreviation: "Sen. Moran", "H.R. 1" and "(S. 2691)" are one sentence, not three.
# A citation written after the stop ("... Act. [S3]") stays with its sentence because "[" does not start one.
_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'“(*])")
_ABBREV = re.compile(r"(?:\b(?:H\.R|S|Sen|Rep|Res|Con|J|Inc|Corp|Co|Ltd|L\.L\.C|Jr|Sr|Dr|Mr|Ms|Mrs|St|No|Nos|Pub|"
                     r"U\.S|U\.S\.A|vs|e\.g|i\.e|etc|Gov|Dept|Sec|Art|Fig)|\b[A-Z])\.$")
_MARKDOWN = re.compile(r"\*\*|__|^\s*(?:[-*+]|\d+[.)]|#+)\s+")


def sentences(text: str) -> list[str]:
    """Split an answer into sentences, one list item or line at a time, without markdown markers."""
    out = []
    for line in text.splitlines():
        line = _MARKDOWN.sub("", line).strip()
        parts: list[str] = []
        for p in _SENT_END.split(line):
            if parts and _ABBREV.search(parts[-1]):
                parts[-1] += " " + p
            else:
                parts.append(p)
        out += [p.strip() for p in parts if p.strip()]
    return out


def check_citations(text: str, n_sources: int) -> dict:
    """Citation check: unknown source numbers and sentences without any citation."""
    cited = {int(m) for m in _CITE.findall(text)}
    unknown = sorted(c for c in cited if not 1 <= c <= n_sources)
    uncited = [s for s in sentences(text) if len(s) > 40 and not _CITE.search(s) and not s.endswith(":")]
    return dict(cited=sorted(cited - set(unknown)), unknown=unknown, uncited=uncited)


# ---- non-English questions: the encoder (bge-small) and BM25 only know English, so a Korean question found
# unrelated documents. With a key, Haiku rewrites the question as an English search query first; the answer
# is still written from the original question, in its language.
TRANSLATE_MODEL = "claude-haiku-5-5"
_NON_LATIN = re.compile(r"[^\x00-\x7f\u00c0-\u024f\u2000-\u206f]")


def needs_translation(q: str) -> bool:
    """True when a fifth or more of the letters are outside the Latin script (Korean, Chinese, ...)."""
    letters = [c for c in q if c.isalpha()]
    return bool(letters) and sum(bool(_NON_LATIN.match(c)) for c in letters) / len(letters) >= 0.2


def english_query(question: str, api_key: str) -> dict:
    """English search query for a non-English question, written by Haiku with the user's key.
    Returns the query and token usage."""
    if not api_key:
        raise ValueError("an API key is required")
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=TRANSLATE_MODEL, max_tokens=1000, output_config={"effort": "low"},
        system="Rewrite the question as one short English search query for U.S. bill summaries and corporate "
               "lobbying reports. Keep bill numbers, names, years and Congress numbers. Reply with the query only.",
        messages=[{"role": "user", "content": question}])
    text = " ".join(b.text for b in resp.content if b.type == "text").strip().strip('"')
    return dict(query=text or question, input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens)


def answer(question: str, srcs: list[dict], api_key: str, model: str = "claude-sonnet-5-5") -> dict:
    """Ask Claude with the user's own key. Returns text, model used, token usage, stop reason.
    The key is always passed in explicitly: the app never reads a key from .env,
    the environment or a local login, so a deployed copy cannot spend the owner's credit."""
    if not api_key:
        raise ValueError("an API key is required")
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    kw = dict(model=model, max_tokens=4000, system=SYSTEM,
              output_config={"effort": "medium"},
              messages=[{"role": "user", "content": prompt(question, srcs)}])
    if model == "claude-sonnet-5-5":  # re-run a safety-declined request on a fallback model
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
    else:
        resp = client.messages.create(**kw)
    text = "".join(b.text for b in resp.content if b.type == "text")
    u = resp.usage
    return dict(text=text, model=resp.model, stop_reason=resp.stop_reason,
                input_tokens=u.input_tokens, output_tokens=u.output_tokens)

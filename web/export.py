"""Bake the repository's data into small files the static site reads in the browser (web/site/data/<version>/).

  core.json            firms, legislators, issue codes, policy areas, counts, sizes
  map/<year>.json      positions and groups of that year's points; map/<year>.z their 300-d vectors (int8)
  bills/<congress>.json  bill ids, titles, policy areas and where their summary sits in search/d/
  graph.z              every link, one typed column after another
  words/vocab.json     vocabulary; words/<n>.json per word and period: uses, cosines, nearest words
  analysis.json        tables of the Analysis and Data tabs
  search/              compressed sentence vectors, keyword postings and the documents (web/search_index.py)

`.z` files are gzip; the page unpacks them itself, because Pages does not compress binary types.
Run through web/build.sh.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from legmap import align, analysis, eval_tables, graph, issue_map, load  # noqa: E402
from web import fetch, search_index  # noqa: E402

SITE = ROOT / "web" / "site"
WORD_SHARDS = 512
WORD_NEIGHBORS = 25
TOP_WORDS = 200
RELS = ("lobbied", "sponsored", "issue", "linked")  # bill -> policy area is read from bills/*.json


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def write_z(path: Path, *arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays), 9, mtime=0))


def fnv(text: str) -> int:
    """FNV-1a, 32 bit: names the shard of a word. web/site/js/data.js has the same function."""
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h = (h ^ b) * 0x01000193 & 0xFFFFFFFF
    return h


def none(v):
    return None if pd.isna(v) else v


class Entities:
    """Numbers for firms, legislators, bills, issue codes and policy areas, shared by every file."""

    def __init__(self):
        nodes = graph.nodes()
        of = {k: nodes[nodes.kind == k] for k in graph.KINDS}
        self.nodes = nodes
        self.firms = [n.split(":", 1)[1] for n in of["firm"].index]
        self.legs = [n.split(":", 1)[1] for n in of["legislator"].index]
        self.issues = [n.split(":", 1)[1] for n in of["issue"].index]
        self.areas = [n.split(":", 1)[1] for n in of["area"].index]
        b = load.bills()
        cong = b.bill_id.str.rsplit("-", n=1).str[1].astype(int)
        self.bills = b.assign(congress=cong).sort_values("congress", kind="stable").reset_index(drop=True)
        self.no = {"firm": {v: i for i, v in enumerate(self.firms)},
                   "legislator": {v: i for i, v in enumerate(self.legs)},
                   "bill": {v: i for i, v in enumerate(self.bills.bill_id)},
                   "issue": {v: i for i, v in enumerate(self.issues)},
                   "area": {v: i for i, v in enumerate(self.areas)}}


def export_bills(e: Entities, out: Path, doc_of: dict[str, tuple[int, int]]) -> list:
    spans = []
    for c, d in e.bills.groupby("congress"):
        docs = [doc_of.get(i, (-1, 0)) for i in d.bill_id]
        write_json(out / "bills" / f"{c}.json", {
            "id": [i.rsplit("-", 1)[0] for i in d.bill_id],
            "title": [t if isinstance(t, str) else "" for t in d.title],
            "area": [e.no["area"].get(a.lower(), -1) if isinstance(a, str) else -1 for a in d.policy_area],
            "doc": [a for a, _ in docs], "docs": [n for _, n in docs]})
        spans.append([int(c), int(d.index[0]), len(d)])
    return spans


def export_map(e: Entities, out: Path) -> dict:
    legends = {"bill": [], "firm": [], "legislator": []}
    spots = {}
    for year in load.YEARS:
        p = issue_map.points(year)
        assert p.kind.tolist() == sorted(p.kind, key=["bill", "firm", "legislator"].index)
        lo, hi = float(min(p.x.min(), p.y.min())), float(max(p.x.max(), p.y.max()))
        group = []
        for kind, g in zip(p.kind, p.group):
            if g not in legends[kind]:
                legends[kind].append(g)
            group.append(legends[kind].index(g))
        write_json(out / "map" / f"{year}.json", {
            "n": [int((p.kind == k).sum()) for k in legends],
            "x": ((p.x - lo) / (hi - lo) * 65535).round().astype(int).tolist(),
            "y": ((p.y - lo) / (hi - lo) * 65535).round().astype(int).tolist(),
            "ref": [e.no[k][i] for k, i in zip(p.kind, p.id)], "group": group})
        v = issue_map._year_vectors(year)
        write_z(out / "map" / f"{year}.z", np.round(v * (127 / np.abs(v).max())).astype(np.int8))
        spots[year] = len(p)
    return legends


def export_graph(e: Entities, out: Path) -> dict:
    """Columns per relation: a (firm or legislator), b, year - 2017, weight, detail."""
    g = graph.edges()
    arrays, sizes, details = [], {}, [""]
    for rel in RELS:
        d = g[g.rel == rel]
        a = d.src.str.split(":", n=1).str
        b = d.dst.str.split(":", n=1).str
        ka = {"firm": "firm", "leg": "legislator"}[a[0].iloc[0]]
        kb = {"bill": "bill", "issue": "issue", "leg": "legislator"}[b[0].iloc[0]]
        no_a, no_b = a[1].map(e.no[ka]), b[1].map(e.no[kb])
        assert no_a.notna().all() and no_b.notna().all() and d.weight.max() < 256
        if rel == "linked":
            extra = (pd.to_numeric(d.detail, errors="coerce").fillna(-2) * 1000).round().astype(np.int16)
        else:
            text = d.detail.fillna("").astype(str)
            known = {t: i for i, t in enumerate(details)}
            for t in text.unique():
                if t not in known:
                    known[t] = len(details)
                    details.append(t)
            extra = text.map(known).astype(np.int16)
        d = pd.DataFrame(dict(a=no_a.astype(int), b=no_b.astype(int), y=d.year.astype(int) - 2017,
                              w=d.weight.astype(int), x=extra)).sort_values(["a", "b", "y"])
        sizes[rel] = len(d)
        # 32-bit columns first keeps every column aligned when the page reads the file as one buffer
        arrays.append(d)
    write_z(out / "graph.z",
            *[d.b.to_numpy(np.uint32) for d in arrays], *[d.a.to_numpy(np.uint16) for d in arrays],
            *[d.x.to_numpy(np.int16) for d in arrays],
            *[d.y.to_numpy(np.uint8) for d in arrays], *[d.w.to_numpy(np.uint8) for d in arrays])
    return {"sizes": sizes, "details": details}


def export_words(out: Path) -> dict:
    periods = align.periods() + align.periods(quarterly=True)
    known: dict[str, int] = {}
    for p in periods:
        for w in align.space(p)[0].word:
            known.setdefault(w, len(known))
    names = list(known)
    shards: list[dict] = [{} for _ in range(WORD_SHARDS)]
    top, last, first = {}, {}, {}
    for pi, p in enumerate(periods):
        if pi in (0, len(load.YEARS)):  # yearly and quarterly series each start fresh
            last, first = {}, {}
        words, m = align.space(p)
        ids = np.array([known[w] for w in words.word])
        rotated = m @ align.rotations()[p]
        now = {}
        for lo in range(0, len(m), 2000):
            s = m[lo:lo + 2000] @ m.T
            s[np.arange(len(s)), np.arange(lo, lo + len(s))] = -np.inf
            near = np.argpartition(-s, WORD_NEIGHBORS, axis=1)[:, :WORD_NEIGHBORS]
            cos = np.take_along_axis(s, near, 1)
            order = np.argsort(-cos, axis=1)
            near, cos = np.take_along_axis(near, order, 1), np.take_along_axis(cos, order, 1)
            for j in range(len(s)):
                i = lo + j
                w, v = words.word.iat[i], rotated[i]
                now[w] = v
                first.setdefault(w, v)
                shards[fnv(w) % WORD_SHARDS].setdefault(w, {})[p] = [
                    int(words["count"].iat[i]),
                    round(float(v @ last[w]), 3) if w in last else None, round(float(v @ first[w]), 3),
                    ids[near[j]].tolist(), np.round(cos[j] * 1000).astype(int).tolist()]
        last = now
        t = words.nlargest(TOP_WORDS, "count")
        top[p] = [[known[w], int(c)] for w, c in zip(t.word, t["count"])]
    for i, s in enumerate(shards):
        write_json(out / "words" / f"{i}.json", s)
    write_json(out / "words" / "vocab.json", {"words": names, "top": top})
    return {"shards": WORD_SHARDS, "periods": periods, "notes": analysis.WORD_NOTES}


def table(df: pd.DataFrame) -> dict:
    return {"head": list(df.columns), "rows": [[none(v) for v in r] for r in df.astype(object).itertuples(index=False)]}


def export_analysis(e: Entities, out: Path):
    iss = analysis.issue_shift()
    years = list(load.YEARS)
    firms = iss.pivot_table(index=["issue_code", "issue"], columns="year", values="firms", fill_value=0)[years]
    ind = analysis.proximity_by_industry()
    share = analysis.party_share_vs_proximity()
    results = {n: eval_tables.load_results(n) for n in ("fusion", "models", "context", "graph")}
    write_json(out / "analysis.json", {
        "issues": [[code, name, [int(v) for v in r]] for (code, name), r in zip(firms.index, firms.to_numpy())],
        "topBills": {y: [[e.no["bill"][r.bill_id], int(r.firms), int(r.mentions)]
                         for r in analysis.top_bills(y).itertuples()] for y in years},
        "industries": {m: [[name, [none(v) for v in r]] for name, r in
                           zip(p.index, p.astype(object).to_numpy())]
                       for m in ("ave_cosim", "wave_cosim", "legislators_median")
                       for p in [ind.pivot_table(index="industry", columns="year", values=m).reindex(columns=years)]},
        "party": table(analysis.proximity_by_party()),
        "partyCorrelation": [len(share), round(analysis.correlation(share, "republican_share", "ave_cosim"), 2)],
        "eval": {"questions": table(eval_tables.GROUPS),
                 "settings": table(eval_tables.settings_table(results["fusion"])),
                 "groups": table(eval_tables.groups_table(results["fusion"])),
                 "k": table(eval_tables.k_table(results["fusion"])),
                 "models": table(eval_tables.models_table(results["models"])),
                 "context": table(eval_tables.context_table(results["context"])),
                 "graph": results["graph"]}})


def export_core(e: Entities, out: Path, **more):
    f = load.firms().set_index("firm_id").reindex(e.firms)
    label = e.nodes.label
    group = e.nodes.group
    legs = load.legislators().drop_duplicates("bioguide_id", keep="last").set_index("bioguide_id")
    codes = load.issue_codes().set_index("code").description
    write_json(out / "core.json", {
        "years": list(load.YEARS),
        "firms": [[i, label[f"firm:{i}"], issue_map.industry(s), f"SIC {int(s)} {d}" if pd.notna(s) else ""]
                  for i, s, d in zip(e.firms, f.sic, f.sic_description.fillna(""))],
        "legislators": [[i, label[f"leg:{i}"], group[f"leg:{i}"],
                         " · ".join(str(x) for x in (str(legs.chamber.get(i, "") or "").capitalize(), legs.state.get(i, "")) if x and x == x)]
                        for i in e.legs],
        "issues": [[c, codes.get(c, c)] for c in e.issues],
        "areas": [a.capitalize() for a in e.areas],
        "counts": {"Bills": len(load.bills()), "Firms": len(load.firms()),
                   "Legislators": int(load.legislators().bioguide_id.nunique()),
                   "Lobbying descriptions": len(load.lobbying_issues()),
                   "Firm-bill links": len(load.edges("firm_bill")),
                   "Firm-legislator links": len(load.edges("firm_legislator"))},
        **more})


def main():
    shutil.rmtree(SITE / "data", ignore_errors=True)
    out = SITE / "data" / "new"
    e = Entities()
    search, doc_of = search_index.export(e, out / "search")
    print("search index", flush=True)
    model = fetch.write_model(out / "model")
    spans = export_bills(e, out, doc_of)
    legends = export_map(e, out)
    links = export_graph(e, out)
    print("map and graph", flush=True)
    words = export_words(out)
    export_analysis(e, out)
    export_core(e, out, congresses=spans, legends=legends, graph=links, words=words, search=search, model=model)
    # The folder is named by its content, so browsers may keep the files for good.
    h = hashlib.sha256()
    files = sorted(p for p in out.rglob("*") if p.is_file())
    for p in files:
        h.update(p.relative_to(out).as_posix().encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
        assert p.stat().st_size < 25 * 2**20, f"{p} is over the Cloudflare Pages file limit"
    assert len(files) < 19_000, "Cloudflare Pages takes at most 20,000 files"
    version = h.hexdigest()[:12]
    out.rename(SITE / "data" / version)
    write_json(SITE / "data" / "version.json", {"version": version})
    print(f"{len(files):,} files, {sum(p.stat().st_size for p in (SITE / 'data' / version).rglob('*') if p.is_file()) / 2**20:.0f} MB, version {version}")


if __name__ == "__main__":
    main()

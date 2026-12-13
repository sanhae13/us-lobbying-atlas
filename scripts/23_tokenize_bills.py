"""Tokenize govinfo BILLS bulk XML exactly as the 2025 paper did.

Port of `submission_code/[Final] word2vec.ipynb` (cells 0, 3-5):

* XML: ElementTree, walk root.iter() in document order, keep `elem.text.strip()`
  (the element's OWN leading text only -- not children, not tails) for tags
  text / header / official-title / quoted-block. Each kept string is one "sentence".
* Each sentence -> gensim.utils.simple_preprocess(s, deacc=True)
  (lowercase, strip accents, alphabetic runs only, 2 <= len <= 15) -> drop stopwords
  (NLTK english + short title table contents act cited follows issues related relating amend).
  Empty sentences after filtering are KEPT as [] (the original kept them too).
* Version: introduced text (ih for House types, is for Senate types).
* Year/quarter: from the bill's introduction date (paper used congress.gov `introduced`;
  here the XML's <action-date date="YYYYMMDD">, falling back to <dc:date>).
* Bill types: the paper used HR and S only (default here). --types widens it.

Output parquet columns: bill_id, congress, type, number, version, date, year, quarter,
n_sentences, n_tokens, tokens (list of sentences, each a list of str -- same nesting as
the original bill_text.csv `tokenized` column).

Usage:
  python scripts/23_tokenize_bills.py --zips "source/118/govinfo/BILLS-117-2-*.zip" \
      --years 2022 --out source/118/check/tokens_2022.parquet
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd
from gensim.utils import simple_preprocess

# NLTK english stopwords (nltk 3.9.1 list). Entries with an apostrophe can never match a
# simple_preprocess token, so older/newer NLTK lists give identical results.
NLTK_ENGLISH = """a about above after again against ain all am an and any are aren aren't as at be
because been before being below between both but by can couldn couldn't d did didn didn't do does
doesn doesn't doing don don't down during each few for from further had hadn hadn't has hasn hasn't
have haven haven't having he he'd he'll her here hers herself he's him himself his how i i'd if i'll
i'm in into is isn isn't it it'd it'll it's its itself i've just ll m ma me mightn mightn't more most
mustn mustn't my myself needn needn't no nor not now o of off on once only or other our ours ourselves
out over own re s same shan shan't she she'd she'll she's should shouldn shouldn't should've so some
such t than that that'll the their theirs them themselves then there these they they'd they'll
they're they've this those through to too under until up ve very was wasn wasn't we we'd we'll we're
were weren weren't we've what when where which while who whom why will with won won't wouldn wouldn't
y you you'd you'll your you're yours yourself yourselves you've""".split()
EXTRA = ["short", "title", "table", "contents", "act", "cited", "follows", "issues",
         "related", "relating", "amend"]
STOP_WORDS = frozenset(NLTK_ENGLISH + EXTRA)

KEEP_TAGS = ("text", "header", "official-title", "quoted-block")
INTRO_VERSION = {"hr": "ih", "hres": "ih", "hjres": "ih", "hconres": "ih",
                 "s": "is", "sres": "is", "sjres": "is", "sconres": "is"}
FNAME = re.compile(r"BILLS-(\d+)([a-z]+?)(\d+)([a-z]+\d*)\.xml$")


def extract_sentences(root: ET.Element) -> list[str]:
    out = []
    for elem in root.iter():
        if elem.tag in KEEP_TAGS and elem.text and elem.text.strip():
            out.append(elem.text.strip())
    return out


def preprocess(sent: str) -> list[str]:
    return [w for w in simple_preprocess(sent, deacc=True) if w not in STOP_WORDS]


def intro_date(root: ET.Element) -> pd.Timestamp | None:
    ad = root.find(".//form/action/action-date")
    if ad is not None and re.fullmatch(r"\d{8}", ad.get("date", "")):
        return pd.Timestamp(ad.get("date"))
    # some Senate files have no date attribute and an empty <dc:date>, only "May 5, 2022"
    if ad is not None and ad.text and ad.text.strip():
        d = pd.to_datetime(ad.text.strip(), errors="coerce")
        if pd.notna(d):
            return d
    dc = root.find(".//{http://purl.org/dc/elements/1.1/}date")
    if dc is not None and dc.text and dc.text.strip():
        return pd.to_datetime(dc.text.strip(), errors="coerce")
    return None


def index_zips(paths: list[str], types: set[str]) -> dict:
    """(congress, type, number) -> sorted list of (version, zip path, member name)."""
    idx: dict = {}
    for p in paths:
        with zipfile.ZipFile(p) as z:
            for name in z.namelist():
                m = FNAME.search(name)
                if not m or m.group(2) not in types:
                    continue
                c, t, n, v = m.groups()
                idx.setdefault((int(c), t, int(n)), []).append((name, v, p))
    for k in idx:
        idx[k].sort()  # by file name = the paper's glob order (NTFS, case-insensitive)
    return idx


def pick_file(files: list, btype: str, fallback: bool):
    """The paper: preferred introduced version; else the first file of the bill (glob order)."""
    for name, v, p in files:
        if v == INTRO_VERSION[btype]:
            return name, v, p
    return files[0] if (fallback and files) else None


def tokenize_one(name: str, zpath: str):
    with zipfile.ZipFile(zpath) as z:
        root = ET.fromstring(z.read(name))
    sents = extract_sentences(root)
    return [preprocess(s) for s in sents if len(s.strip()) > 0], intro_date(root)


def load_universe(args) -> pd.DataFrame | None:
    """bill universe + intro date: congress.gov-style (paper: billinfo `introduced`)."""
    if args.billstatus:
        recs = []
        for p in sorted({q for g in args.billstatus for q in glob.glob(g)}):
            with zipfile.ZipFile(p) as z:
                for name in z.namelist():
                    x = z.read(name).decode("utf-8", "replace")
                    t = re.search(r"<bill>.*?<type>([A-Z]+)</type>", x, re.S)
                    n = re.search(r"<bill>\s*<number>(\d+)</number>", x)
                    c = re.search(r"<congress>(\d+)</congress>", x)
                    d = re.search(r"<introducedDate>([\d-]+)</introducedDate>", x)
                    if t and n and c and d:
                        recs.append((int(c.group(1)), t.group(1).lower(), int(n.group(1)), d.group(1)))
        return pd.DataFrame(recs, columns=["congress", "type", "number", "introduced"])
    if args.universe:
        u = pd.read_csv(args.universe)
        m = u["bill"].str.extract(r"^([A-Za-z]+)(\d+)$")
        return pd.DataFrame({"congress": u["congress"].astype(int), "type": m[0].str.lower(),
                             "number": m[1].astype(int), "introduced": u["introduced"]})
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", nargs="+", required=True, help="glob(s) of BILLS-*.zip (all versions)")
    ap.add_argument("--types", default="hr,s", help="comma list; paper used hr,s")
    ap.add_argument("--years", default="", help="comma list of intro years to keep (blank=all)")
    ap.add_argument("--billstatus", nargs="*", default=[],
                    help="BILLSTATUS-*.zip glob(s): bill universe + introducedDate (paper-equivalent)")
    ap.add_argument("--universe", default="", help="csv with congress,bill,introduced (e.g. HR123)")
    ap.add_argument("--no-fallback", action="store_true",
                    help="introduced versions only (paper fell back to the first other version)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    types = set(a.types.split(","))
    paths = sorted({p for g in a.zips for p in glob.glob(g)})
    if not paths:
        sys.exit("no zips matched")
    idx = index_zips(paths, types)
    uni = load_universe(a)
    if uni is None:  # XML-only mode: every bill that has an introduced version
        keys = [(k, None) for k, f in idx.items() if pick_file(f, k[1], False)]
    else:
        uni = uni[uni["type"].isin(types)].copy()
        uni["introduced"] = pd.to_datetime(uni["introduced"], errors="coerce")
        if a.years:
            uni = uni[uni["introduced"].dt.year.isin([int(y) for y in a.years.split(",")])]
        keys = [((r.congress, r.type, r.number), r.introduced) for r in uni.itertuples()]

    rows, errors, missing = [], [], []
    for (c, t, n), udate in sorted(keys, key=lambda kv: kv[0]):
        f = pick_file(idx.get((c, t, n), []), t, not a.no_fallback)
        if f is None:
            missing.append(f"{t.upper()}{n}")
            continue
        name, v, zp = f
        try:
            toks, xdate = tokenize_one(name, zp)
        except ET.ParseError as e:  # the paper's bare `except: pass` dropped these
            errors.append((name, str(e)))
            continue
        rows.append({
            "bill_id": f"{t.upper()}{n}", "congress": c, "type": t, "number": n,
            "version": v, "date": udate if udate is not None else xdate, "xml_date": xdate,
            "n_sentences": len(toks), "n_tokens": sum(map(len, toks)), "tokens": toks,
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["xml_date"] = pd.to_datetime(df["xml_date"])
    df["year"] = df["date"].dt.year.astype("Int64")
    df["quarter"] = df["date"].dt.quarter.astype("Int64")
    nodate = df["year"].isna()
    if nodate.any():
        print(f"WARNING: {nodate.sum()} bills without a parseable date: "
              f"{df.loc[nodate, 'bill_id'].tolist()[:20]}")
    if a.years:
        df = df[df["year"].isin([int(y) for y in a.years.split(",")])]
    print(f"versions used: {df['version'].value_counts().to_dict()}")
    print(f"universe bills with no XML at all: {len(missing)} {missing[:20]}")
    print(f"parse errors: {len(errors)}")
    cols = ["bill_id", "congress", "type", "number", "version", "date", "xml_date", "year",
            "quarter", "n_sentences", "n_tokens", "tokens"]
    df = df[cols].sort_values(["congress", "type", "number"]).reset_index(drop=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    if errors or missing:
        Path(a.out).with_suffix(".issues.txt").write_text(
            "\n".join([f"parse_error\t{n}\t{e}" for n, e in errors]
                      + [f"no_xml\t{b}" for b in missing]), encoding="utf-8")
    print(f"wrote {len(df)} rows -> {a.out}")


if __name__ == "__main__":
    main()

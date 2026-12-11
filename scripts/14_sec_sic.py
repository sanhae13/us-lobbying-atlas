"""Step 14: SEC CIK and SIC industry codes for our firms (public replacement for NAICS).

  python scripts/14_sec_sic.py --out .

SEC EDGAR asks automated clients to identify themselves ("name email") and
to stay under 10 requests per second. The User-Agent is read from the
SEC_USER_AGENT environment variable or the git-ignored .env file; it is
never written anywhere. Downloads are cached in raw/sec/ (gitignored):
  company_tickers.json      listed companies (CIK, ticker, name)
  cik-lookup-data.txt       every EDGAR entity name and CIK, current and former
  submissions/CIK*.json     one per candidate CIK: SIC code, names, tickers

Matching: a firm's normalised name (legmap.lda.norm_name, spaces removed) is
compared with normalised EDGAR names (state tags like "/DE/" removed). Among
the candidates, one with an SIC code wins, then one with a ticker, then the
one with the most recent filing. Firms with no
candidate keep an empty SIC (mostly private companies and trade groups).

Writes data/meta/firm_sec.csv: firm_id, cik, sec_name, ticker, sic, sic_description, match
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from legmap.lda import norm_name  # noqa: E402

# first words that are ordinary words or places, checked by hand: never match on them alone
COMMON_FIRST = frozenset({"FRANCO", "GLOBE", "METRO", "WINCHESTER"})
GAP = 0.15  # seconds between requests (< 10 per second)
STATE_TAG = re.compile(r"\s*/[A-Z]{2,4}/?\s*$")  # EDGAR names end in "/DE/", "/NEW/" ...


def key(name: str) -> str:
    """Matching key: normalised name without spaces ("MCDONALD S" == "MCDONALDS")."""
    return norm_name(STATE_TAG.sub("", name)).replace(" ", "")


def sorted_key(name: str) -> str:
    """Word-order-free key: EDGAR often lists names surname-first ("SMITH A O CORP")."""
    return " ".join(sorted(norm_name(STATE_TAG.sub("", name)).split()))


def alt_names(raw: str) -> list[str]:
    """Names to try for one LDA client name: itself and any name in parentheses ("UPS (UNITED PARCEL SERVICE)")."""
    alts = [m for m in re.findall(r"\(([^()]{4,})\)", raw)
            if not re.match(r"(?i)\s*(f/?k/?a|formerly|d/?b/?a|on behalf|obo)\b", m)]
    # "GLOBE MANUFACTURING, A SUBSIDIARY OF MSA SAFETY INC." / "WINCHESTER AMMUNITION DIVISION, OLIN CORP"
    alts += re.findall(r"(?i)(?:subsidiary of|division of|division,|affiliate of)\s+(.{4,})$", raw)
    return alts + [raw]  # parent and alternate names first


def user_agent(root: Path) -> str:
    ua = os.environ.get("SEC_USER_AGENT")
    env = root / ".env"
    if not ua and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("SEC_USER_AGENT="):
                ua = line.split("=", 1)[1].strip()
    if not ua:
        sys.exit("Set SEC_USER_AGENT ('name email') in the environment or .env first.")
    return ua


class Sec:
    def __init__(self, ua: str, cache: Path):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        self.cache, self.last = cache, 0.0
        cache.mkdir(parents=True, exist_ok=True)

    def get(self, url: str, name: str) -> bytes:
        p = self.cache / name
        if p.exists():
            return p.read_bytes()
        for attempt in range(5):
            time.sleep(max(0.0, self.last + GAP - time.time()))
            self.last = time.time()
            r = self.s.get(url, timeout=60)
            if r.status_code == 200:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(r.content)
                return r.content
            if r.status_code == 404:
                return b""
            time.sleep(2 ** attempt * 5)
        raise RuntimeError(f"{url}: HTTP {r.status_code}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sec = Sec(user_agent(a.out), a.out / "raw/sec")
    firms = pd.read_csv(a.out / "data/meta/firms.csv")
    names = pd.read_csv(a.out / "data/lda/client_firm.csv")[["firm_id", "client_name", "norm"]].drop_duplicates()

    tick = json.loads(sec.get("https://www.sec.gov/files/company_tickers.json", "company_tickers.json"))
    tickers = {}
    for v in tick.values():
        tickers.setdefault(int(v["cik_str"]), v["ticker"])
    lookup = sec.get("https://www.sec.gov/Archives/edgar/cik-lookup-data.txt", "cik-lookup-data.txt")
    by_norm, by_sorted = {}, {}
    for line in lookup.decode("latin-1").splitlines():
        name, _, rest = line.rstrip(":").rpartition(":")
        if rest.isdigit():
            by_norm.setdefault(key(name), set()).add(int(rest))
            by_sorted.setdefault(sorted_key(name), set()).add(int(rest))
    for v in tick.values():
        by_norm.setdefault(key(v["title"]), set()).add(int(v["cik_str"]))
        by_sorted.setdefault(sorted_key(v["title"]), set()).add(int(v["cik_str"]))

    listed = [(norm_name(STATE_TAG.sub("", v["title"])).split(), int(v["cik_str"])) for v in tick.values()]
    first_word = {}
    for t, c in listed:
        if t:
            first_word.setdefault(t[0], set()).add(c)
    rows = []
    for fid, grp in names.groupby("firm_id"):
        names = set(grp.norm) | {n for raw in grp.client_name for n in alt_names(raw)}
        cands = set().union(*(by_norm.get(key(n), set()) for n in names))
        if not cands:  # same words in another order, only for names of two or more words
            cands = set().union(*(by_sorted.get(sorted_key(n), set()) for n in names
                                  if len(norm_name(n).split()) >= 2))
        how = None
        if not cands:  # listed companies only: unique word-prefix in either direction, or unique first word
            for n in names:
                w = norm_name(n).split()
                if not w:
                    continue
                hit = {c for t, c in listed if t[:len(w)] == w or (len(t) >= 2 and w[:len(t)] == t)}
                if len(hit) == 1:
                    cands, how = hit, "prefix, listed"
                    break
                first = first_word.get(w[0], set())
                if len(w[0]) >= 5 and len(first) == 1 and w[0] not in COMMON_FIRST:
                    cands, how = first, "first word, listed"
                    break
        if not cands:
            rows.append(dict(firm_id=fid, match="none"))
            continue
        best = None
        for cik in sorted(cands, key=lambda c: (c not in tickers, -c))[:6]:
            raw = sec.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", f"submissions/CIK{cik:010d}.json")
            if not raw:
                continue
            j = json.loads(raw)
            recent = j.get("filings", {}).get("recent", {}).get("filingDate", [])
            score = (bool(j.get("sic")), cik in tickers, max(recent) if recent else "")
            if best is None or score > best[0]:
                best = (score, dict(firm_id=fid, cik=cik, sec_name=j.get("name"),
                                    ticker=tickers.get(cik, ""), sic=j.get("sic") or "",
                                    sic_description=j.get("sicDescription") or "",
                                    match=how or ("name, listed" if cik in tickers else "name")))
        rows.append(best[1] if best else dict(firm_id=fid, match="none"))
    out = pd.DataFrame(rows, columns=["firm_id", "cik", "sec_name", "ticker", "sic", "sic_description", "match"])
    out["cik"] = out.cik.astype("Int64")
    out.to_csv(a.out / "data/meta/firm_sec.csv", index=False)
    info = dict(step="14_sec_sic", time=time.strftime("%Y-%m-%d %H:%M:%S"), firms=len(firms),
                matched=int(out.cik.notna().sum()), with_sic=int((out.sic.fillna("") != "").sum()),
                listed=int(out.match.str.contains("listed", na=False).sum()),
                by_rule=out.match.value_counts().to_dict(),
                matched_filings_share=round(float(firms.set_index("firm_id").n_filings
                                                  .reindex(out[out.cik.notna()].firm_id).sum()
                                                  / firms.n_filings.sum()), 3))
    with open(a.out / "build_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

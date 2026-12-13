"""Download govinfo bulk zips, the SEC exchange ticker list and congress-legislators.

  python scripts/20_fetch_118.py --root <project root>

Resumable: a file is skipped when it exists with the expected size (govinfo
listings give sizes). Writes <root>/source/118/{govinfo,sec,legislators}/ and
appends to <root>/source/118/bulk_fetch.log. Generic User-Agent, no personal data.
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

UA = "us-lobbying-atlas research script (python urllib)"
GOV = "https://www.govinfo.gov/bulkdata"
BILL_TYPES = ["hr", "s", "hjres", "sjres", "hconres", "sconres", "hres", "sres"]

# (collection, congress, session or None)
JOBS = [("BILLS", 118, 1), ("BILLS", 118, 2), ("BILLS", 117, 2),
        ("BILLSTATUS", 118, None), ("BILLSUM", 118, None)]
OTHER = [
    ("sec/company_tickers_exchange.json", "https://www.sec.gov/files/company_tickers_exchange.json"),
    ("legislators/legislators-current.csv", "https://unitedstates.github.io/congress-legislators/legislators-current.csv"),
    ("legislators/legislators-historical.csv", "https://unitedstates.github.io/congress-legislators/legislators-historical.csv"),
    ("legislators/legislators-current.yaml", "https://unitedstates.github.io/congress-legislators/legislators-current.yaml"),
    ("legislators/legislators-historical.yaml", "https://unitedstates.github.io/congress-legislators/legislators-historical.yaml"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    a = p.parse_args()
    base = Path(a.root) / "source" / "118"
    logf = base / "bulk_fetch.log"

    def log(msg):
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(logf, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def get(url, accept="*/*"):
        backoff = 10
        for _ in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
                with urllib.request.urlopen(req, timeout=300) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    log(f"HTTP {e.code} {url}")
                    return None
                log(f"HTTP {e.code} {url}, retry in {backoff}s")
            except Exception as e:  # network
                log(f"error {e} {url}, retry in {backoff}s")
            time.sleep(backoff)
            backoff *= 2
        log(f"FAILED {url}")
        return None

    def save(rel, url, size=None):
        dest = base / rel
        if dest.exists() and (size is None or dest.stat().st_size == size):
            return "skip"
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = get(url)
        if data is None:
            return "fail"
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        log(f"saved {rel} ({len(data) / 1e6:.1f} MB)")
        time.sleep(1)
        return "ok"

    manifest = []
    for coll, cong, sess in JOBS:
        for bt in BILL_TYPES:
            path = f"{coll}/{cong}/{sess}/{bt}" if sess else f"{coll}/{cong}/{bt}"
            raw = get(f"{GOV}/json/{path}", "application/json")
            if raw is None:
                continue
            files = json.loads(raw).get("files", [])
            zips = {f["name"]: f for f in files if f["name"].endswith(".zip")}
            if not zips:
                log(f"no zip in {path} ({len(files)} files listed)")
            for name, f in zips.items():
                st = save(f"govinfo/{name}", f["link"], f.get("size"))
                manifest.append({"path": path, "file": name, "size": f.get("size"), "status": st})
            time.sleep(1)
    for rel, url in OTHER:
        manifest.append({"path": rel, "url": url, "status": save(rel, url)})
    (base / "bulk_manifest.json").write_text(json.dumps(manifest, indent=1))
    log("bulk done: " + json.dumps({s: sum(m["status"] == s for m in manifest) for s in ("ok", "skip", "fail")}))


if __name__ == "__main__":
    main()

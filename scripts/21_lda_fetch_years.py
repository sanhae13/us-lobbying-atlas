"""Download every LDA filing (LD-1/LD-2) for given filing years from the LDA.gov API.

  python scripts/21_lda_fetch_years.py --root <project root> --years 2023 2024
  python scripts/21_lda_fetch_years.py --root <project root> --status

Writes to <root>/source/118/lda/:
  filings_<year>.jsonl   one full filing record per line (as returned by /api/v1/filings/)
  pages_<year>.txt       page numbers already saved (progress file; resume skips them)
  fetch.log, ACCESS.json (access dates + Senate OPR disclaimer)

Pages are requested with ordering=dt_posted (oldest first), so filings posted
while the run is going land on the last pages and earlier page numbers keep
their content. Resumable: run again and saved pages are skipped. The same
filing can appear twice if the order shifts; later steps dedupe on filing_uuid.

Rate limit, retries and API-key handling are copied from scripts/lda_fetch.py
(15 requests/minute anonymous, 120 with LDA_API_KEY in .env).
"""
import argparse
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://lda.gov/api/v1/filings/"
PAGE = 25
UA = "us-lobbying-atlas research script (python urllib)"
stop = False


def on_signal(*_):
    global stop
    stop = True


def read_env_key(root: Path):
    if os.environ.get("LDA_API_KEY"):
        return os.environ["LDA_API_KEY"].strip()
    env = root / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "LDA_API_KEY" and v.strip():
                return v.strip().strip("'\"")
    return None


class Client:
    def __init__(self, key, log):
        self.key, self.log = key, log
        self.gap = 60 / (110 if key else 14)
        self.last, self.n = 0.0, 0

    def get(self, params):
        url = API + "?" + urllib.parse.urlencode(params)
        headers = {"Accept": "application/json", "User-Agent": UA}
        if self.key:
            headers["Authorization"] = f"Token {self.key}"
        backoff = 30
        while True:
            wait = self.gap - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            self.n += 1
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    ra = e.headers.get("Retry-After")
                    w = int(ra) + 1 if ra and ra.isdigit() else 65
                    self.log(f"429 throttled, waiting {w}s")
                    time.sleep(w)
                    continue
                if e.code in (401, 403) and self.key:
                    self.log(f"{e.code} with API key; continuing without key")
                    self.key, self.gap = None, 60 / 14
                    continue
                if e.code >= 500:
                    self.log(f"{e.code} server error, retry in {backoff}s")
                else:
                    self.log(f"{e.code} for {url}; skipping")
                    return None
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                self.log(f"network error ({e}), retry in {backoff}s")
            if stop:
                raise KeyboardInterrupt
            time.sleep(backoff)
            backoff = min(backoff * 2, 600)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--years", nargs="+", type=int, default=[2023, 2024])
    p.add_argument("--status", action="store_true")
    a = p.parse_args()
    root = Path(a.root)
    out_dir = root / "source" / "118" / "lda"
    out_dir.mkdir(parents=True, exist_ok=True)
    logf, access_f = out_dir / "fetch.log", out_dir / "ACCESS.json"
    state_f = out_dir / "totals.json"
    totals = json.loads(state_f.read_text()) if state_f.exists() else {}

    def log(msg):
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(logf, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def done_pages(y):
        f = out_dir / f"pages_{y}.txt"
        return {int(x) for x in f.read_text().split()} if f.exists() else set()

    if a.status:
        for y in a.years:
            n = totals.get(str(y), {}).get("pages")
            print(y, f"{len(done_pages(y))}/{n or '?'} pages")
        return

    lock = open(out_dir / "run.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another run is already downloading; exiting")
        return

    key = read_env_key(root)
    cli = Client(key, log)
    acc = json.loads(access_f.read_text(encoding="utf-8")) if access_f.exists() else {}
    today = datetime.now(timezone.utc).date().isoformat()
    acc.setdefault("first_access", today)
    acc["last_access"] = today
    acc["source"] = API
    acc["disclaimer"] = ("Senate Office of Public Records cannot vouch for the data or analyses "
                         "derived from these data after the data have been retrieved from LDA.gov.")
    access_f.write_text(json.dumps(acc, indent=2), encoding="utf-8")
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    log(f"start, {'API key' if key else 'anonymous (15/min)'}")
    incomplete = False
    t0, n0 = time.time(), 0
    try:
        for y in a.years:
            base = {"filing_year": y, "page_size": PAGE, "ordering": "dt_posted"}
            first = cli.get({**base, "page": 1})
            if first is None:
                incomplete = True
                continue
            npages = -(-first["count"] // PAGE)
            totals[str(y)] = {"count": first["count"], "pages": npages, "checked": datetime.now().isoformat(timespec="seconds")}
            state_f.write_text(json.dumps(totals, indent=2))
            done = done_pages(y)
            log(f"{y}: {first['count']:,} filings, {npages:,} pages, {len(done):,} already saved")
            store = open(out_dir / f"filings_{y}.jsonl", "a", encoding="utf-8")
            pagef = open(out_dir / f"pages_{y}.txt", "a", encoding="utf-8")
            for pg in range(1, npages + 1):
                if stop:
                    break
                if pg in done:
                    continue
                data = first if pg == 1 else cli.get({**base, "page": pg})
                if data is None:
                    incomplete = True
                    continue
                for rec in data.get("results", []):
                    store.write(json.dumps(rec, ensure_ascii=False) + "\n")
                store.flush()
                pagef.write(f"{pg}\n")
                pagef.flush()
                n0 += 1
                if n0 % 50 == 0:
                    rate = n0 / max(time.time() - t0, 1) * 3600
                    left = npages - len(done) - n0
                    log(f"{y}: page {pg:,}/{npages:,}, {rate:,.0f} pages/h, ~{max(left, 0) / max(rate, 1):.1f} h left in this year")
            store.close()
            pagef.close()
            if len(done_pages(y)) < npages:
                incomplete = True
    except KeyboardInterrupt:
        incomplete = True
    log("stopped; run again to resume" if incomplete or stop else "complete")
    if incomplete or stop:
        sys.exit(3)


if __name__ == "__main__":
    main()

"""Re-collect the sample firms' lobbying filings from the LDA.gov REST API.

The 2025 project used LobbyView, whose terms forbid redistribution. The same
filings are public Lobbying Disclosure Act reports, and LobbyView's
`report_uuid` equals LDA's `filing_uuid`, so this script downloads each one
from LDA.gov. The raw JSON stays local (raw/ is git-ignored); later steps
turn it into the public tables.

Resumable: run it again and it skips what is already saved. Safe to stop
at any time (Ctrl+C or closing the window).

  python scripts/lda_fetch.py --src source --out .            # run
  python scripts/lda_fetch.py --src source --out . --status   # progress only

Targets come from source/Data/lobbyview/text.csv (46,798 filings, 2017-2022).

Batching: the API has no multi-id filter and returns 25 filings a page.
Targets are grouped by registrant-client pair (LobbyView registrant_id equals
LDA registrant id); each pair has one LDA client id, and ?client_id=.. lists
all of that pair's filings. Name-based filters were tried first and missed
about a quarter of the pairs, because client names in LobbyView often differ
from LDA (e.g. "WAL-MART STORES INC" vs "WALMART INC."). Anything not found
that way is fetched by id (?filing_uuid=..).

Rate limits (LDA API terms): 15 requests/minute without a key, 120 with one.
Put `LDA_API_KEY=...` in .env (git-ignored) to use a key; the script picks
it up on the next start.

Citing (LDA API terms): record the access date, and state that "Senate
Office of Public Records cannot vouch for the data or analyses derived from
these data after the data have been retrieved from LDA.gov." Access dates
are written to raw/lda/ACCESS.json.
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

import pandas as pd

API = "https://lda.gov/api/v1/filings/"
PAGE = 25
UA = "us-lobbying-atlas research script (python urllib)"

stop = False


def on_signal(*_):
    global stop
    stop = True
    print("\nstopping after the current request...", flush=True)


def read_env_key(root: Path) -> str | None:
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
    def __init__(self, key: str | None, log):
        self.key = key
        self.gap = 60 / (110 if key else 14)  # stay a little under the limit
        self.last = 0.0
        self.n = 0
        self.log = log

    def get(self, params: dict) -> dict:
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
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    ra = e.headers.get("Retry-After")
                    w = int(ra) + 1 if ra and ra.isdigit() else 65
                    self.log(f"429 throttled, waiting {w}s")
                    time.sleep(w)
                    continue
                if e.code in (401, 403) and self.key:
                    self.log(f"{e.code} with API key; check LDA_API_KEY in .env. Continuing without key.")
                    self.key = None
                    self.gap = 60 / 14
                    continue
                if e.code >= 500:
                    self.log(f"{e.code} server error, retry in {backoff}s")
                else:
                    self.log(f"{e.code} for {url}; giving up on this request")
                    return {"count": 0, "results": [], "error": e.code}
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                self.log(f"network error ({e}), retry in {backoff}s")
            if stop:
                raise KeyboardInterrupt
            time.sleep(backoff)
            backoff = min(backoff * 2, 600)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="original project folder (holds Data/lobbyview/text.csv)")
    p.add_argument("--out", required=True, help="project root; raw JSON goes to <out>/raw/lda/")
    p.add_argument("--status", action="store_true", help="print progress and exit")
    p.add_argument("--no-batch", action="store_true", help="fetch every filing by id")
    a = p.parse_args()
    src, root = Path(a.src), Path(a.out)
    raw = root / "raw" / "lda"
    raw.mkdir(parents=True, exist_ok=True)
    store, done_f, logf, access_f = raw / "filings.jsonl", raw / "groups_done.txt", raw / "fetch.log", raw / "ACCESS.json"

    def log(msg):
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(logf, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    t = pd.read_csv(src / "Data" / "lobbyview" / "text.csv",
                    usecols=["report_uuid", "client_name", "registrant_id", "registrant_name", "filing_year"]).drop_duplicates("report_uuid")
    targets = set(t.report_uuid)

    have, client_of = set(), {}  # client_of: filing_uuid -> LDA client id
    if store.exists():
        with open(store, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    have.add(rec["filing_uuid"])
                    client_of[rec["filing_uuid"]] = rec["client"]["id"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    pass  # a line cut off by a hard stop; that filing is fetched again
    done = set(done_f.read_text(encoding="utf-8").splitlines()) if done_f.exists() else set()
    missing_f = raw / "not_found.txt"
    not_found = set(missing_f.read_text(encoding="utf-8").splitlines()) if missing_f.exists() else set()

    left = targets - have - not_found
    print(f"targets {len(targets):,} | saved {len(have & targets):,} | not on LDA {len(not_found):,} | left {len(left):,}")
    if a.status or not left:
        return

    global _lock
    _lock = open(raw / "run.lock", "a+")
    try:  # one run at a time (lda_fetch.cmd restarts the script if it is killed)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(_lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another run is already downloading; exiting")
        return

    key = read_env_key(root)
    cli = Client(key, log)
    log(f"start: {len(left):,} filings left, {'API key' if key else 'anonymous (15/min)'}")
    acc = json.loads(access_f.read_text(encoding="utf-8")) if access_f.exists() else {}
    today = datetime.now(timezone.utc).date().isoformat()
    acc.setdefault("first_access", today)
    acc["last_access"] = today
    acc["source"] = API
    acc["disclaimer"] = ("Senate Office of Public Records cannot vouch for the data or analyses "
                         "derived from these data after the data have been retrieved from LDA.gov.")
    access_f.write_text(json.dumps(acc, indent=2), encoding="utf-8")

    out = open(store, "a", encoding="utf-8")

    def save(rec):
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        have.add(rec["filing_uuid"])
        client_of[rec["filing_uuid"]] = rec["client"]["id"]

    t0, saved0 = time.time(), len(have)

    def progress():
        got = len(have & targets)
        rate = (len(have) - saved0) / max(time.time() - t0, 1) * 3600
        log(f"saved {got:,}/{len(targets):,} ({got / len(targets):.1%}), {cli.n:,} requests, {rate:,.0f} filings/h")

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    try:
        # 1. registrant-client pairs. LobbyView's registrant_id is LDA's registrant id, and
        # LDA gives each registrant-client pair one client id, so ?client_id=.. returns every
        # filing of that pair (all years) 25 at a time. The client id comes from a filing of
        # the pair already saved, or from fetching one of its filings by id.
        pair_of = dict(zip(t.report_uuid, zip(t.registrant_id, t.client_name)))
        cid_of = {pair_of[u]: c for u, c in client_of.items() if u in pair_of}
        pairs = (t[t.report_uuid.isin(left - have)]
                 .groupby(["registrant_id", "client_name"]).report_uuid.apply(set))
        for (rid, cname), ids in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
            if stop:
                break
            gkey = f"pair\t{rid}\t{cname}"
            ids = ids - have
            if a.no_batch or gkey in done or not ids:
                continue
            cid = cid_of.get((rid, cname))
            if cid is None:
                if len(ids) < 2:
                    continue  # step 2 fetches it by id
                uid = sorted(ids)[0]
                data = cli.get({"filing_uuid": uid})
                res = [r for r in data.get("results", []) if r.get("filing_uuid") == uid]
                if not res:
                    continue
                save(res[0])
                cid = cid_of[(rid, cname)] = res[0]["client"]["id"]
                ids = ids - have
            page = 1
            while ids and not stop:
                data = cli.get({"client_id": cid, "page_size": PAGE, "page": page})
                for rec in data.get("results", []):
                    if rec["filing_uuid"] in targets and rec["filing_uuid"] not in have:
                        save(rec)
                ids = ids - have
                if not data.get("next"):
                    break
                page += 1
            out.flush()
            if not stop:
                done_f.open("a", encoding="utf-8").write(gkey + "\n")
            if cli.n % 50 == 0:
                progress()
        # 2. whatever is still missing, one by one
        for i, uid in enumerate(sorted(targets - have - not_found)):
            if stop:
                break
            data = cli.get({"filing_uuid": uid})
            res = [r for r in data.get("results", []) if r.get("filing_uuid") == uid]
            if res:
                save(res[0])
            elif "error" not in data:
                not_found.add(uid)
                missing_f.open("a", encoding="utf-8").write(uid + "\n")
            if i % 100 == 0:
                out.flush()
                progress()
    except KeyboardInterrupt:
        pass
    finally:
        out.close()
        progress()
        left = targets - have - not_found
        log("stopped; run again to resume" if left else "complete")
    if left:
        sys.exit(3)


if __name__ == "__main__":
    main()

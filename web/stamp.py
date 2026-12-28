"""Give the site's own code an address that changes with its content (web/site/app/<hash>/).

The domain tells browsers to keep .css and .js for hours, so a new page could otherwise run with
an old stylesheet. Only the Cloudflare build runs this, because it rewrites index.html.
"""
import hashlib
import shutil
import sys
from pathlib import Path

PARTS = ("style.css", "js", "vendor")


def stamp(site: Path) -> str:
    files = sorted(f for p in PARTS for f in ([site / p] if (site / p).is_file() else (site / p).rglob("*")) if f.is_file())
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(site).as_posix().encode() + b"\0" + f.read_bytes())
    code = h.hexdigest()[:12]
    for f in files:
        to = site / "app" / code / f.relative_to(site)
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, to)
    page = (site / "index.html").read_text(encoding="utf-8")
    for old in ('href="style.css"', 'href="vendor/', 'src="js/'):
        if page.count(old) != 1:
            raise SystemExit(f"index.html should have {old} once")
        page = page.replace(old, old.replace('="', f'="app/{code}/'))
    (site / "index.html").write_text(page, encoding="utf-8")
    return code


if __name__ == "__main__":
    print("code version", stamp(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "site"))

#!/bin/sh
# Builds web/site/data/ from the data in this repository. Cloudflare Pages runs this on every
# deployment and publishes web/site. Takes two to five minutes.
set -eu
cd "$(dirname "$0")/.."
python -m pip install -q -r web/requirements.txt
python -m web.export
# On Cloudflare only: it rewrites index.html, which would show up as a change in a working copy.
if [ "${CF_PAGES:-}" = 1 ]; then python -m web.stamp; fi

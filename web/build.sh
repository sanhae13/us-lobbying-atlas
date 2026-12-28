#!/bin/sh
# Builds web/site/data/ from the data in this repository. Cloudflare Pages runs this on every
# deployment and publishes web/site. Takes two to five minutes.
set -eu
cd "$(dirname "$0")/.."
python -m pip install -q -r web/requirements.txt
python -m web.export

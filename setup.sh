#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum -c models/SHA256SUMS
python3 -m venv .venv
backend=${1:-cu132}
case "$backend" in
    cu132|cpu) ;;
    *) echo "Usage: ./setup.sh [cu132|cpu]" >&2; exit 2 ;;
esac
.venv/bin/python -m pip install "torch==2.15.0+$backend" "torchvision==0.29.2+$backend" --index-url "https://download.pytorch.org/whl/$backend"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check

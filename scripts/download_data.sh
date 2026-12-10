#!/usr/bin/env bash
# Download FER2013 (pixels) and FERPlus (crowd votes) into data/.
#
# FER2013 needs a Kaggle account: create an API token (Kaggle > Settings >
# API > Create New Token) and put it at ~/.kaggle/kaggle.json, or download
# fer2013.csv manually from Kaggle and place it at data/fer2013.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

if [[ ! -f data/fer2013new.csv ]]; then
  echo "Downloading FERPlus labels..."
  curl -fsSL -o data/fer2013new.csv https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv
fi

if [[ ! -f data/fer2013.csv ]]; then
  KAGGLE=$(command -v kaggle || true)
  [[ -z "$KAGGLE" && -x .venv/bin/kaggle ]] && KAGGLE=.venv/bin/kaggle
  if [[ -n "$KAGGLE" ]]; then
    echo "Downloading FER2013 from Kaggle..."
    "$KAGGLE" datasets download -d deadskull7/fer2013 -p data --unzip
  else
    echo "Kaggle CLI not found. Install it (pip install kaggle) or download fer2013.csv by hand into data/." >&2
    exit 1
  fi
fi

# FERPlus rows only line up with the original, unshuffled CSV: 35,887 images + header.
rows=$(wc -l < data/fer2013.csv | tr -d ' ')
plus=$(wc -l < data/fer2013new.csv | tr -d ' ')
echo "fer2013.csv: $rows lines, fer2013new.csv: $plus lines (both should be 35888)"
if [[ "$rows" != "35888" || "$plus" != "35888" ]]; then
  echo "WARNING: unexpected line count; the files may not align." >&2
fi

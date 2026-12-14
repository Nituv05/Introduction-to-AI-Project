#!/usr/bin/env bash
# Finish RQ5 once the webcam set exists: evaluate the 12 trained checkpoints on it,
# rebuild every table (rq5.tex included) and the report PDF.
#
#   1. capture:  .venv/bin/python demo/app.py --checkpoints runs_fair/final/vit_small_frac1_seed2/best.pt
#                press c, then 0-7 for the emotion you are acting, q to quit
#   2. finish:   bash scripts/finish_rq5.sh            (or: bash scripts/finish_rq5.sh path/to/set)
#
# webcam_set/ holds faces: it is git-ignored and must never be committed or shared publicly.
set -euo pipefail
cd "$(dirname "$0")/.."

SET="${1:-webcam_set}"
PY="${PY:-.venv/bin/python}"
RUNS="${RUNS:-runs_paper}"

if [ ! -d "$SET" ]; then
  echo "No $SET/ folder yet. Capture it first:" >&2
  echo "  $PY demo/app.py --checkpoints runs_fair/final/vit_small_frac1_seed2/best.pt" >&2
  echo "  (press c, then 0-7 for the emotion you are acting, q to quit)" >&2
  exit 1
fi

echo "== Webcam set: $SET"
total=0
for d in "$SET"/*/; do
  n=$(find "$d" -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) | wc -l | tr -d ' ')
  printf '  %-10s %s\n' "$(basename "$d")" "$n"
  total=$((total + n))
done
echo "  total      $total"
[ "$total" -gt 0 ] || { echo "No images in $SET/" >&2; exit 1; }

ckpts=()
for m in vgg_cnn resnet18 convnext_tiny vit_small; do
  for s in 0 1 2; do
    if [ -f "$RUNS/${m}_frac1_seed$s/best.pt" ]; then ckpts+=("$RUNS/${m}_frac1_seed$s"); fi
  done
done
[ "${#ckpts[@]}" -gt 0 ] || { echo "No checkpoints under $RUNS/ (extract runs_fair.zip and assemble runs_paper first)" >&2; exit 1; }

echo "== Evaluating ${#ckpts[@]} checkpoints"
PYTHONPATH=src "$PY" -m fer.evaluate --runs "${ckpts[@]}" --external "webcam=$SET"

echo "== Rebuilding tables"
"$PY" scripts/analyze.py --runs "$RUNS"
"$PY" scripts/rq5.py tables

if command -v latexmk >/dev/null 2>&1; then
  echo "== Building report"
  (cd report && latexmk -pdf -interaction=nonstopmode -quiet main.tex >/dev/null 2>&1) \
    && echo "  report/main.pdf updated" || echo "  LaTeX build failed: see report/main.log"
fi
echo "Done. Webcam results: report/tables/rq5.tex and results/tables/rq5.csv"

#!/usr/bin/env bash
# Compile the TikZ architecture figures (report/figures/*.tex -> *.pdf), used by the report and slides.
# Shapes in the figures are measured on src/fer/models/factory.py at the input sizes of configs/fair/.
set -euo pipefail
cd "$(dirname "$0")/../report/figures"
for f in arch_cnn arch_resnet arch_convnext arch_vit regimes pipeline; do
  pdflatex -interaction=nonstopmode -halt-on-error "$f.tex" >/dev/null || { echo "failed: $f (see report/figures/$f.log)"; exit 1; }
  echo "  report/figures/$f.pdf"
done
rm -f ./*.aux ./*.log

#!/usr/bin/env bash
# Extra runs for the transfer-learning study, on a CUDA machine (about 1 hour on a recent GPU).
#
#   bash scripts/run_extra_gpu.sh                          # run in the foreground
#   nohup bash scripts/run_extra_gpu.sh > extra.out 2>&1 &  # or in the background; tail -f extra.out
#   GPU=1 MAX_GPU_GB=10 bash scripts/run_extra_gpu.sh       # pick a GPU / cap its memory
#   DRY_RUN=1 bash scripts/run_extra_gpu.sh                 # print the plan, train nothing
#
# 1. Same-architecture control (18 runs): ResNet-18 from random weights, with exactly the
#    fair protocol of the pretrained ResNet-18 (128 px, same recipe, learning rate chosen
#    from the same grid on validation, 3 seeds, 1-25% label subsets) -> runs_fair_scratch/.
#    Comparing it with runs_fair/ isolates the effect of ImageNet pretraining.
# 2. Budget check (4 runs): pretrained and scratch ResNet-18, seed 0, with all labels and
#    with 1%, trained for twice the budget without early stopping -> runs_fair_long/.
#    Shows whether the scratch model only lacks training time.
#
# Runs are resumable: if it stops, run the same command again. Finished runs are skipped.
# At the end it writes runs_extra.zip: send it to Tín.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-}
if [[ -z "$PY" ]]; then
  if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
fi
MAX_GPU_GB=${MAX_GPU_GB:-10}
[[ -n "${GPU:-}" ]] && export CUDA_VISIBLE_DEVICES=$GPU
DRY_RUN=${DRY_RUN:-0}
SCRATCH_DIR=runs_fair_scratch
LONG_DIR=runs_fair_long
PRETRAINED_LR_FALLBACK=0.001   # runs_fair/selected_resnet18.json, if that file is not on this machine
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$DRY_RUN" != 1 && "${REQUIRE_CUDA:-1}" == 1 ]]; then
  $PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; p = torch.cuda.get_device_properties(0); print(f'GPU: {p.name}, {p.total_memory / 2**30:.0f} GB, cap ${MAX_GPU_GB} GB')"
fi
if [[ ! -f data/fer2013.csv || ! -f data/fer2013new.csv ]]; then
  bash scripts/download_data.sh
fi
git log -1 --format='code version: %h %s' 2>/dev/null || true
mkdir -p logs

COMMON=("max_gpu_gb=${MAX_GPU_GB}" num_workers=4)
DRY=(); [[ "$DRY_RUN" == 1 ]] && DRY=(--dry-run)

echo "== 1/2 ResNet-18 from random weights, fair protocol -> $SCRATCH_DIR/"
# out_dir must differ from runs_fair/: otherwise run_fair.py reuses the pretrained sweep.
$PY scripts/run_fair.py --models resnet18 --rq2 "${DRY[@]}" \
  --set pretrained=false "out_dir=$SCRATCH_DIR" "${COMMON[@]}" 2>&1 | tee -a logs/extra_scratch.log

selected_lr() {  # selected_lr <selected_resnet18.json> <fallback>
  if [[ -f "$1" ]]; then $PY -c "import json, sys; print(json.load(open(sys.argv[1]))['lr'])" "$1"; else echo "$2"; fi
}
LR_PRE=$(selected_lr runs_fair/selected_resnet18.json "$PRETRAINED_LR_FALLBACK")
LR_SCR=$(selected_lr "$SCRATCH_DIR/selected_resnet18.json" "")
if [[ -z "$LR_SCR" ]]; then
  if [[ "$DRY_RUN" == 1 ]]; then LR_SCR="<chosen in step 1>"; else echo "ERROR: step 1 did not select a learning rate" >&2; exit 1; fi
fi

echo "== 2/2 Twice the budget, no early stopping (seed 0) -> $LONG_DIR/"
echo "   learning rates: pretrained $LR_PRE, scratch $LR_SCR"
for init in pretrained scratch; do
  if [[ $init == pretrained ]]; then pre=true; lr=$LR_PRE; else pre=false; lr=$LR_SCR; fi
  for frac in 1.0 0.01; do
    if [[ $frac == 1.0 ]]; then fname=1; else fname=$frac; fi   # run names use f"{fraction:g}"
    name="resnet18_frac${fname}_seed0_${init}"
    if [[ -f "$LONG_DIR/$name/metrics.json" ]]; then echo "   done: $name"; continue; fi
    # Fair protocol budget is 30 epochs / 1,500 updates; here 60 epochs / 3,000 updates,
    # always run to the end (patience=0); the checkpoint is still the best validation epoch.
    args=(--config configs/fair/resnet18.yaml --set "${COMMON[@]}" "pretrained=$pre" "lr=$lr" seed=0
          "train_fraction=$frac" epochs=60 min_steps=3000 patience=0 "out_dir=$LONG_DIR" "tag=$init"
          keep_checkpoint=false)
    if [[ "$DRY_RUN" == 1 ]]; then echo "   would run: $name (${args[*]})"; continue; fi
    echo "   training $name"
    $PY -m fer.train "${args[@]}" 2>&1 | tee -a logs/extra_long.log
  done
done
[[ "$DRY_RUN" == 1 ]] && exit 0

echo "== Summary (test accuracy)"
$PY - "$SCRATCH_DIR" "$LONG_DIR" <<'EOF'
import json, sys
from pathlib import Path
for root in sys.argv[1:]:
    for m in sorted(Path(root).glob("**/metrics.json")):
        t = json.loads(m.read_text())["test"]
        print(f"  {str(m.parent):52s} acc {t['accuracy'] * 100:5.1f}  macro-F1 {t['macro_f1'] * 100:5.1f}")
EOF
n_scratch=$(find "$SCRATCH_DIR" -name metrics.json | wc -l | tr -d ' ')
n_long=$(find "$LONG_DIR" -name metrics.json | wc -l | tr -d ' ')
echo "runs: $n_scratch in $SCRATCH_DIR (expected 19: 4 sweep + 15 final, seed 0 is copied from the sweep), $n_long in $LONG_DIR (expected 4)"

rm -f runs_extra.zip
files=("$SCRATCH_DIR" "$LONG_DIR" logs/extra_scratch.log logs/extra_long.log)
if command -v zip >/dev/null; then zip -qr runs_extra.zip "${files[@]}"; else $PY -m zipfile -c runs_extra.zip "${files[@]}"; fi
ls -lh runs_extra.zip
echo "FINISHED: send runs_extra.zip to Tín"

#!/usr/bin/env bash
# Fair protocol on your own CUDA machine (instead of the Kaggle notebook).
#
#   bash scripts/run_fair_gpu.sh            # sessions A, B, C one after another (recommended)
#   MAX_GPU_GB=10 bash scripts/run_fair_gpu.sh
#
# Runs are resumable: if it stops, run the same command again. At the end it writes
# runs_fair.zip (upload it to the team Drive).
set -euo pipefail
cd "$(dirname "$0")/.."
MAX_GPU_GB=${MAX_GPU_GB:-10}
PY=${PY:-python}

if [[ "${REQUIRE_CUDA:-1}" == 1 ]]; then
  $PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; p = torch.cuda.get_device_properties(0); print(f'GPU: {p.name}, {p.total_memory / 2**30:.0f} GB, cap ${MAX_GPU_GB} GB')"
fi
bash scripts/download_data.sh

COMMON=(--set "max_gpu_gb=${MAX_GPU_GB}" num_workers=4)
mkdir -p logs
# A: scratch CNN + ResNet-18 and their RQ2 subsets; B: ConvNeXt-T; C: ViT-S/16 (the largest, ~5-7 GB).
$PY scripts/run_fair.py --models vgg_cnn resnet18 --rq2 "${COMMON[@]}" 2>&1 | tee -a logs/fair_A.log
$PY scripts/run_fair.py --models convnext_tiny "${COMMON[@]}" 2>&1 | tee -a logs/fair_B.log
$PY scripts/run_fair.py --models vit_small "${COMMON[@]}" 2>&1 | tee -a logs/fair_C.log

grep -h "peak_gpu" logs/fair_*.log | tail -n 5 || true
cat runs_fair/selected_*.json
rm -f runs_fair.zip
if command -v zip >/dev/null; then zip -qr runs_fair.zip runs_fair logs; else $PY -m zipfile -c runs_fair.zip runs_fair logs; fi
ls -lh runs_fair.zip
echo "FINISHED: upload runs_fair.zip to the team Drive"

#!/usr/bin/env bash
# One-click fair-protocol training on a Linux machine with an NVIDIA GPU.
#
#   bash train_fair_oneclick.sh          set everything up and start training in the background
#   bash train_fair_oneclick.sh status   progress (runs done / 48), GPU memory, last log lines
#   bash train_fair_oneclick.sh log      follow the log live (Ctrl+C only stops watching)
#   bash train_fair_oneclick.sh stop     stop training (run the script again later to resume)
#
# Options (environment variables):
#   MAX_GPU_GB=10                 GPU memory cap per run (shared card)
#   FER2013_CSV=/path/fer2013.csv use a local copy instead of downloading with a Kaggle token
#   WORKDIR=./Introduction-to-AI-Project   where the repository is cloned
#   GPU=0                         which GPU to use (CUDA_VISIBLE_DEVICES)
#
# When it finishes, upload runs_fair.zip (printed by `status`) to the team Drive.
set -euo pipefail

REPO_URL=${REPO_URL:-https://github.com/Nituv05/Introduction-to-AI-Project.git}
MAX_GPU_GB=${MAX_GPU_GB:-10}
GPU=${GPU:-0}
REQUIRE_CUDA=${REQUIRE_CUDA:-1}
RUNNER=${RUNNER:-scripts/run_fair_gpu.sh}
TOTAL_RUNS=48   # 4 models x (4 learning rates + 2 extra seeds) + 2 models x 4 fractions x 3 seeds

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# Find the repository: this script's own checkout, or WORKDIR (cloned if missing).
SELF_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$SELF_DIR/run_fair.py" ]]; then
  REPO=$(cd "$SELF_DIR/.." && pwd)
else
  REPO=$(mkdir -p "${WORKDIR:-$PWD/Introduction-to-AI-Project}" && cd "${WORKDIR:-$PWD/Introduction-to-AI-Project}" && pwd)
fi
PID_FILE="$REPO/fair.pid"
LOG="$REPO/fair.out"

running() { [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

status() {
  cd "$REPO"
  local sweep final seed0 done
  sweep=$(find runs_fair/sweep -name metrics.json 2>/dev/null | wc -l)
  final=$(find runs_fair/final -name metrics.json 2>/dev/null | wc -l)
  seed0=$(find runs_fair/final -maxdepth 1 -name '*_frac1_seed0' 2>/dev/null | wc -l)  # copied, not trained
  done=$((sweep + final - seed0))
  if running; then echo "State: RUNNING (pid $(cat "$PID_FILE"))"
  elif [[ -f runs_fair.zip && $done -ge $TOTAL_RUNS ]]; then echo "State: FINISHED -> upload $REPO/runs_fair.zip to the team Drive"
  else echo "State: NOT RUNNING (start or resume with: bash $0)"; fi
  echo "Runs done: $done / $TOTAL_RUNS"
  for f in runs_fair/selected_*.json; do [[ -f "$f" ]] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f\"  selected lr for {d['model']}: {d['lr']:g} (val acc {d['val_accuracy']:.4f})\")" "$f"; done
  grep -ho 'peak_gpu=[0-9.]*GB' logs/fair_*.log 2>/dev/null | sort -t= -k2 -n | tail -1 | sed 's/^/  highest peak GPU memory so far: /' || true
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader | sed 's/^/  GPU /'
  if [[ -f "$LOG" ]]; then echo "--- last log lines:"; grep -E '^\[|Error|error|Traceback|WARNING' "$LOG" | tail -n 8; fi
}

case "${1:-start}" in
  status) status; exit 0 ;;
  log)    exec tail -n 30 -f "$LOG" ;;
  stop)
    if running; then
      pid=$(cat "$PID_FILE"); kill -- "-$pid" 2>/dev/null || kill "$pid"; rm -f "$PID_FILE"
      echo "Stopped. Run 'bash $0' again to resume (finished runs are kept)."
    else echo "Nothing is running."; fi
    exit 0 ;;
  start) ;;
  *) fail "unknown command '$1' (use: start, status, log, stop)" ;;
esac

running && { echo "Training is already running (pid $(cat "$PID_FILE"))."; status; exit 0; }

say "1/5 Checking the machine"
for tool in git curl; do command -v $tool >/dev/null || fail "$tool is not installed"; done
PYTHON=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v $cand >/dev/null && $cand -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then PYTHON=$cand; break; fi
done
[[ -n "$PYTHON" ]] || fail "Python >= 3.10 not found"
echo "Python: $($PYTHON --version)"
if [[ "$REQUIRE_CUDA" == 1 ]]; then
  command -v nvidia-smi >/dev/null || fail "nvidia-smi not found: this machine has no NVIDIA driver"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
fi
export CUDA_VISIBLE_DEVICES=$GPU

say "2/5 Getting the code"
if [[ -d "$REPO/.git" ]]; then
  git -C "$REPO" pull --ff-only -q || echo "(could not update the code; using the current copy)"
else
  git clone -q "$REPO_URL" "$REPO"
fi
cd "$REPO"
git log -1 --format='code version: %h %s'

say "3/5 Python environment (.venv)"
if [[ ! -x .venv/bin/python ]]; then
  # --system-site-packages: reuse a CUDA build of torch if the machine already has one.
  $PYTHON -m venv --system-site-packages .venv || fail "cannot create a venv (on Ubuntu: apt install python3-venv, or use conda)"
fi
PY="$PWD/.venv/bin/python"
$PY -m pip install -q --upgrade pip
if ! $PY -c 'import torch, torchvision, sys; sys.exit(not torch.cuda.is_available())' 2>/dev/null; then
  echo "Installing PyTorch (CUDA build)..."
  $PY -m pip install -q torch torchvision
  if [[ "$REQUIRE_CUDA" == 1 ]] && ! $PY -c 'import torch, sys; sys.exit(not torch.cuda.is_available())'; then
    echo "Default build cannot see the GPU (old driver?); trying the CUDA 11.8 build..."
    $PY -m pip install -q --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu118
  fi
fi
$PY -m pip install -q -e . timm numpy pandas scipy scikit-learn pyyaml pillow tqdm kaggle
if [[ "$REQUIRE_CUDA" == 1 ]]; then
  $PY -c 'import torch; assert torch.cuda.is_available(), "PyTorch cannot see the GPU"; p = torch.cuda.get_device_properties(0); print(f"torch {torch.__version__}, GPU {p.name} {p.total_memory / 2**30:.0f} GB")' \
    || fail "PyTorch cannot use the GPU. Check 'nvidia-smi' and ask the team."
fi

say "4/5 Data (FER2013 + FERPlus labels)"
mkdir -p data
if [[ -n "${FER2013_CSV:-}" && ! -f data/fer2013.csv ]]; then cp "$FER2013_CSV" data/fer2013.csv; fi
if [[ ! -f data/fer2013.csv && ! -f ~/.kaggle/kaggle.json && -z "${KAGGLE_USERNAME:-}" ]]; then
  fail "FER2013 is missing. Either put your Kaggle token at ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token),
       or run:  FER2013_CSV=/path/to/fer2013.csv bash $0"
fi
PATH="$PWD/.venv/bin:$PATH" bash scripts/download_data.sh
$PY - <<'EOF'
from fer.data.ferplus import load_ferplus
d = load_ferplus("data/fer2013.csv", "data/fer2013new.csv", cache_path="data/ferplus_majority.npz")
n = {s: len(d.indices(s)) for s in ("train", "val", "test")}
print(n)
assert n == {"train": 25060, "val": 3199, "test": 3153}, "unexpected split sizes: wrong fer2013.csv?"
EOF

say "5/5 Starting training in the background (A: CNN + ResNet-18 + RQ2, B: ConvNeXt-T, C: ViT-S)"
# The job writes its own pid (it leads its own process group with setsid, so `stop` ends every child).
rm -f "$PID_FILE"
JOB='echo $$ > "$0"; exec env PY="$1" MAX_GPU_GB="$2" bash "$3"'
SETSID=$(command -v setsid || true)
nohup $SETSID bash -c "$JOB" "$PID_FILE" "$PY" "$MAX_GPU_GB" "$RUNNER" >> "$LOG" 2>&1 < /dev/null &
for _ in 1 2 3 4 5 6 7 8 9 10; do [[ -s "$PID_FILE" ]] && break; sleep 0.5; done
sleep 5
running || { tail -n 20 "$LOG"; fail "training stopped right away (log above)"; }
ME="$REPO/scripts/train_fair_oneclick.sh"
cat <<EOF

Training started (pid $(cat "$PID_FILE")); you can close the terminal / SSH session.
Estimated time on a 24 GB-class GPU: about 4-5 hours.

  bash $ME status   # progress, GPU memory
  bash $ME log      # live log
  bash $ME stop     # stop; run 'bash $ME' again to resume

When status says FINISHED, upload $REPO/runs_fair.zip to the team Drive.
EOF

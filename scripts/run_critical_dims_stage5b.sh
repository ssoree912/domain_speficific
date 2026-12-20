#!/usr/bin/env bash
# Stage 5 step 3 re-run after the OverflowError fix in student_tale.accuracy (degenerate digit-loop completions):
# TALE on the two students, lm-eval of the pruned checkpoints, geometry (full + pruned), report.
#   nohup bash scripts/run_critical_dims_stage5b.sh > logs/critical_dims_stage5b.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
ST="$SPY scripts/probes/student_tale.py"
step() { echo "[$(date '+%F %T')] $*"; }
run_student() {  # NAME CKPT TRAIN_JSONL  (checkpoints and baseline lm-eval already exist from stage 5)
  local NAME=$1 CKPT=$2 TRAIN=$3
  step "tale $NAME"; $ST tale --ckpt "$CKPT" --name "$NAME"
  if [ -f "ckpt/${NAME}_tale/config.json" ]; then
    step "eval ${NAME}_tale"; PY=$SPY MODEL_PATH="$ROOT/ckpt/${NAME}_tale" MODEL_NAME="${NAME}_tale" bash scripts/run_student_eval.sh gsm8k
  fi
  step "geometry $NAME"; $ST geometry --ckpt "$CKPT" --name "$NAME" --train "$TRAIN"
}
run_student b1k_s43 ckpt/aug1k_naivelladab2_gsm8k_n1000_s43 data/synth/aug_naive_lladab2/gsm8k/n1000/train.jsonl
run_student gold1k_s43 ckpt/gold1k_s43 data/train/gsm8k/gold_n1000.jsonl
$ST report > /dev/null
step "done"

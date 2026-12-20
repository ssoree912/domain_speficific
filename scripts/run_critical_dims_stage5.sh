#!/usr/bin/env bash
# Critical-units diagnosis, stage 5 (docs/LLADA_ONLY_PLAN.md 8-9): waits for stage 4 (neurons / MedQA), then
#   1. neuron selection on held-out GSM8K train problems (not the seeds the proxy and gen runs score), to check that
#      "zeroing math-salient neurons improves GSM8K" (stage 4) is not selection on the evaluation set
#   2. TALE (greedy layer pruning, TAPIOCA) on LLaDA: validation = GSM8K train proxy / MedQA seeds 0-49, evaluation =
#      real decoding on GSM8K seeds 0-47 and MedQA seeds 50-99, plus the cross-domain transfer of each pruning
#   3. TALE on two students (B 1k = LLaDA seed-canvas data, gold 1k = real GSM8K), each: train, lm-eval test, TALE on
#      200 real train problems, lm-eval test of the pruned model, layer-wise distance profiles (ID synthetic vs OOD real)
#   nohup bash scripts/run_critical_dims_stage5.sh > logs/critical_dims_stage5.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
P="$SPY scripts/probes/llada_critical_dims.py"; ST="$SPY scripts/probes/student_tale.py"
step() { echo "[$(date '+%F %T')] $*"; }

while pgrep -f "llada_critical_dims.py (attr|ablate|gen|report)" >/dev/null; do sleep 60; done
step "stage 4 finished"

step "1. neuron selection on held-out GSM8K train"
$P attr --unit neurons --domains gsm8ktrain
$P ablate --domain gsm8k --cond neuronspec:200:gsm8ktrain:general --cond neuronspec:1000:gsm8ktrain:general \
  --cond neurontop:1000:gsm8ktrain --cond neuronspec:1000:gsm8ktrain:medqa
$P ablate --domain general --cond neuronspec:1000:gsm8ktrain:general
$P gen --domain gsm8k --cond neuronspec:200:gsm8ktrain:general --cond neuronspec:1000:gsm8ktrain:general

step "2. TALE on LLaDA"
$P tale --domain gsm8ktrain --n 48 --name gsm8ktrain
$P tale --domain medqa --n 50 --name medqa
$P gen --domain gsm8k --cond tale:gsm8ktrain --cond tale:medqa
$P gen --domain medqa --start 50 --n 50 --cond none --cond tale:medqa --cond tale:gsm8ktrain
$P report > /dev/null

step "3. students"
$ST val-set
run_student() {  # NAME CKPT TRAIN_JSONL
  local NAME=$1 CKPT=$2 TRAIN=$3
  [ -f "$CKPT/config.json" ] || { step "train $NAME"; $SPY scripts/train_student.py --data "$TRAIN" --out "$CKPT" --seed 43; }
  step "eval $NAME"; PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k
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

#!/usr/bin/env bash
# Skeleton method without answer filtering (docs/DLLM_SKELETON.md 9.4): data, then students with seeds 42/43/44.
#   nohup bash scripts/run_skel_nofilter.sh > logs/skel_nofilter.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
GPY=~/.conda/envs/diffgemma/bin/python
SPY=~/.conda/envs/future-dllm/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N="${N:-500}"; SEEDS="${SEEDS:-42 43 44}"
D="data/synth/skel_aug_skel/gsm8k/n$N"
step() { echo "[$(date '+%F %T')] $*"; }
step data; $GPY scripts/probes/skel_nofilter.py --dir "$D" --n "$N"
for SEED in $SEEDS; do
  NAME="aug_skelnf_gsm8k_n${N}_s$SEED"; CKPT="ckpt/$NAME"; OUT="results/student/$NAME/gsm8k/len1024/out"
  if ls "$OUT"/*/pangea_acc_* >/dev/null 2>&1; then step "$NAME already evaluated"; continue; fi
  [ -f "$CKPT/config.json" ] || { step "train $NAME"; $SPY scripts/train_student.py --data "$D/train_dgemma_nofilter.jsonl" --out "$CKPT" --seed "$SEED"; }
  step "eval $NAME"
  PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k
  $SPY scripts/pangea_parse.py "$OUT"
  rm -rf "$CKPT"
done
step done

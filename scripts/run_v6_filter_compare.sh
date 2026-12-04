#!/usr/bin/env bash
# v6 checks as a post-filter on the existing skeleton pool (docs/DLLM_SKELETON.md 9.9): the 910 usable rows that pass
# v6 vs 910 random usable rows (v5 control), seeds 42/43/44, 3 epochs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
D=data/synth/skel_aug_skel/gsm8k/n500
step() { echo "[$(date '+%F %T')] $*"; }
for SEED in 42 43 44; do
  for V in v6 v5ctrl; do
    NAME="skel${V}_gsm8k_n910_s$SEED"; CKPT="ckpt/$NAME"; OUT="results/student/$NAME/gsm8k/len1024/out"
    if ls "$OUT"/*/pangea_acc_* >/dev/null 2>&1; then step "$NAME already evaluated"; continue; fi
    [ -f "$CKPT/config.json" ] || { step "train $NAME"; $SPY scripts/train_student.py --data "$D/train_dgemma_${V}_n910.jsonl" --out "$CKPT" --seed "$SEED"; }
    step "eval $NAME"; PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k
    $SPY scripts/pangea_parse.py "$OUT"; rm -rf "$CKPT"
  done
done
step done

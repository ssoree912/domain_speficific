#!/usr/bin/env bash
# (1) Ceiling: real GSM8K train, 500 rows (seeds excluded), same student setup as the augmentation runs (3 epochs).
# (2) More training: the same 500-row sets with ~150 optimizer steps (500 rows / batch 64 = 7.8 steps per epoch,
#     so EPOCHS=19.2), seed 42 first. PANGEA's 3-epoch setting assumes >= 10k rows.
# docs/DLLM_SKELETON.md 9.6.   nohup bash scripts/run_ceiling_and_steps.sh > logs/ceiling_steps.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPOCHS_LONG="${EPOCHS_LONG:-19.2}"; SEEDS_LONG="${SEEDS_LONG:-42}"
step() { echo "[$(date '+%F %T')] $*"; }
train_eval() {  # name data seed epochs
  local NAME=$1 DATA=$2 SEED=$3 EP=$4 CKPT="ckpt/$1" OUT="results/student/$1/gsm8k/len1024/out"
  if ls "$OUT"/*/pangea_acc_* >/dev/null 2>&1; then step "$NAME already evaluated"; return; fi
  [ -f "$CKPT/config.json" ] || { step "train $NAME (epochs $EP)"; $SPY scripts/train_student.py --data "$DATA" --out "$CKPT" --seed "$SEED" --epochs "$EP"; }
  step "eval $NAME"
  PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k
  $SPY scripts/pangea_parse.py "$OUT"
  rm -rf "$CKPT"
}
GOLD=data/train/gsm8k/gold_n500.jsonl
train_eval gold_gsm8k_n500_s42 "$GOLD" 42 3
declare -A SETS=(
  [gold]="$GOLD"
  [naive]=data/synth/aug_naive/gsm8k/n500/train.jsonl
  [evol]=data/synth/aug_evol/gsm8k/n500/train.jsonl
  [skel]=data/synth/skel_aug_skel/gsm8k/n500/train_dgemma.jsonl
  [skelnf]=data/synth/skel_aug_skel/gsm8k/n500/train_dgemma_nofilter.jsonl
)
for SEED in $SEEDS_LONG; do
  for M in gold naive evol skel skelnf; do
    train_eval "long150_${M}_gsm8k_n500_s$SEED" "${SETS[$M]}" "$SEED" "$EPOCHS_LONG"
  done
done
step done

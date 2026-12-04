#!/usr/bin/env bash
# Naive / Evol-Instruct as originally run: an AR model generates AND labels (Gemma 4 26B-A4B-it, same scale as
# DiffusionGemma). Compared with the skeleton method on DiffusionGemma (docs/DLLM_SKELETON.md 9.5).
#   nohup bash scripts/run_aug_ar_baselines.sh > logs/aug_ar_baselines.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
GPY=~/.conda/envs/diffgemma/bin/python
SPY=~/.conda/envs/future-dllm/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N="${N:-500}"; SEEDS="${SEEDS:-42 43 44}"; METHODS="${METHODS:-naive evol}"
step() { echo "[$(date '+%F %T')] $*"; }
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
for M in $METHODS; do
  T="data/synth/aug_${M}_ar/gsm8k/n$N/train.jsonl"
  if [ "$(lines "$T")" -lt "$N" ]; then step "generate $M (gemma4)"; $GPY scripts/baselines_gen.py "$M" --n "$N" --lm gemma4 --tag ar; fi
  for SEED in $SEEDS; do
    NAME="aug_${M}ar_gsm8k_n${N}_s$SEED"; CKPT="ckpt/$NAME"; OUT="results/student/$NAME/gsm8k/len1024/out"
    if ls "$OUT"/*/pangea_acc_* >/dev/null 2>&1; then step "$NAME already evaluated"; continue; fi
    [ -f "$CKPT/config.json" ] || { step "train $NAME"; $SPY scripts/train_student.py --data "$T" --out "$CKPT" --seed "$SEED"; }
    step "eval $NAME"
    PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k
    $SPY scripts/pangea_parse.py "$OUT"
    rm -rf "$CKPT"
  done
done
step done

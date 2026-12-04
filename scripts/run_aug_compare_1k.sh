#!/usr/bin/env bash
# Augmentation comparison at n = 1000 (docs/DLLM_SKELETON.md 9.7), all generated and labeled by DiffusionGemma.
# Grows the n = 500 runs instead of starting over: their questions / labels / skeletons are kept, only the
# missing rows are generated, and write / verify / annotate touch only new skeletons (--incremental).
#   naive, evol   baselines_gen.py --n 1000 --reuse <n500 dir>      (1250 questions, first 1000 with an answer)
#   skel          skeleton pool grown to 1250 kept (same dir as n500), select 1000 -> train_dgemma_n1000.jsonl
#   skelnf        same questions, no answer filtering            -> train_dgemma_nofilter_n1000.jsonl
#   gold          real GSM8K train 1000 (seeds 43 / 44; seed 42 by run_gold1k.sh)
# Students: Llama-3.2-1B, 3 epochs, seeds 42 / 43 / 44.   nohup bash scripts/run_aug_compare_1k.sh > logs/aug_compare_1k.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
GPY=~/.conda/envs/diffgemma/bin/python
SPY=~/.conda/envs/future-dllm/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEEDS="${SEEDS:-42 43 44}"; MAXK="${MAXK:-1250}"
step() { echo "[$(date '+%F %T')] $*"; }
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
while pgrep -f "[r]un_gold1k.sh" >/dev/null; do sleep 60; done   # one model job on the GPU at a time

train_eval() {  # name data seed
  local NAME=$1 DATA=$2 SEED=$3 CKPT="ckpt/$1" OUT="results/student/$1/gsm8k/len1024/out"
  if ls "$OUT"/*/pangea_acc_* >/dev/null 2>&1; then step "$NAME already evaluated"; return; fi
  [ -f "$CKPT/config.json" ] || { step "train $NAME ($(lines "$DATA") rows)"; $SPY scripts/train_student.py --data "$DATA" --out "$CKPT" --seed "$SEED"; }
  step "eval $NAME"
  PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k
  $SPY scripts/pangea_parse.py "$OUT"
  rm -rf "$CKPT"
}

# --- data ---
for M in naive evol; do
  T="data/synth/aug_$M/gsm8k/n1000/train.jsonl"
  [ "$(lines "$T")" -ge 1000 ] || { step "generate $M 1k"; $GPY scripts/baselines_gen.py "$M" --n 1000 --reuse "data/synth/aug_$M/gsm8k/n500"; }
done
A="--tag aug_skel --v5 --n 500 --lm dgemma --gens dgemma"
D="data/synth/skel_aug_skel/gsm8k/n500"
step "skel skeleton (grow to $MAXK)"
$GPY scripts/skeleton_gen.py skeleton $A --plan gsm8k_n10000.jsonl --cand 4 --repair 2 --batch-size 16 \
    --lenient-json --keep-all --chunk 192 --max-kept "$MAXK"
step "skel skeletons kept: $(lines "$D/skeleton.jsonl")"
step "skel write";    $GPY scripts/skeleton_gen.py write --gen dgemma $A --relations --incremental
step "skel verify";   $GPY scripts/skeleton_gen.py verify $A --incremental
step "skel annotate"; $GPY scripts/skeleton_gen.py annotate --gen dgemma $A --verified-only --resample 3 --incremental
step "skel select";   $GPY scripts/skeleton_gen.py select $A --size 1000 --train-suffix _n1000
step "skel nofilter"; $GPY scripts/probes/skel_nofilter.py --dir "$D" --n 1000 --suffix _n1000

# --- students ---
for SEED in $SEEDS; do
  train_eval "aug1k_naive_gsm8k_n1000_s$SEED"  data/synth/aug_naive/gsm8k/n1000/train.jsonl "$SEED"
  train_eval "aug1k_evol_gsm8k_n1000_s$SEED"   data/synth/aug_evol/gsm8k/n1000/train.jsonl "$SEED"
  train_eval "aug1k_skel_gsm8k_n1000_s$SEED"   "$D/train_dgemma_n1000.jsonl" "$SEED"
  train_eval "aug1k_skelnf_gsm8k_n1000_s$SEED" "$D/train_dgemma_nofilter_n1000.jsonl" "$SEED"
  [ "$SEED" = 42 ] || train_eval "gold_gsm8k_n1000_s$SEED" data/train/gsm8k/gold_n1000.jsonl "$SEED"
done
step done

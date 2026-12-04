#!/usr/bin/env bash
# Augmentation comparison on GSM8K, every method generated AND labeled by DiffusionGemma 26B-A4B-it
# (docs/DLLM_SKELETON.md): N training rows per method, Llama-3.2-1B students with seeds 42/43/44.
#   naive  seed examples -> new problem                       scripts/baselines_gen.py naive
#   evol   Evol-Instruct (WizardLM) from the seeds            scripts/baselines_gen.py evol
#   skel   skeleton-first (program-checked answers)           scripts/skeleton_gen.py, checker = DiffusionGemma
# Order: baselines -> their students -> skeleton data -> its students (baseline results come first).
# Resumable: every stage checks its outputs; skeleton generation resumes by chunk; evaluated students are skipped.
#   nohup bash scripts/run_aug_compare.sh > logs/aug_compare.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
GPY=~/.conda/envs/diffgemma/bin/python      # generation (transformers >= 5.8)
SPY=~/.conda/envs/future-dllm/bin/python    # student training / eval / parser
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N="${N:-500}"; SEEDS="${SEEDS:-42 43 44}"; METHODS="${METHODS:-naive evol skel}"
MAXK="${MAXK:-$((N * 3 / 2))}"   # skeletons to keep: usable ~ kept x verified x label ok, then the step quota
step() { echo "[$(date '+%F %T')] $*"; }
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

train_eval() {  # name data seed
  local NAME=$1 DATA=$2 SEED=$3 CKPT="ckpt/$1"
  local OUT="results/student/$NAME/gsm8k/len1024/out"
  if ls "$OUT"/*/pangea_acc_* >/dev/null 2>&1; then step "$NAME already evaluated"; return; fi
  if [ ! -f "$CKPT/config.json" ]; then
    step "train $NAME ($(lines "$DATA") rows)"; $SPY scripts/train_student.py --data "$DATA" --out "$CKPT" --seed "$SEED"
  fi
  step "eval $NAME"
  PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k
  $SPY scripts/pangea_parse.py "$OUT"
  rm -rf "$CKPT"
}

students() {  # method data
  for SEED in $SEEDS; do train_eval "aug_${1}_gsm8k_n${N}_s$SEED" "$2" "$SEED"; done
}

for M in naive evol; do
  case " $METHODS " in *" $M "*) ;; *) continue ;; esac
  T="data/synth/aug_$M/gsm8k/n$N/train.jsonl"
  if [ "$(lines "$T")" -lt "$N" ]; then step "generate $M"; $GPY scripts/baselines_gen.py "$M" --n "$N"; fi
  students "$M" "$T"
done

case " $METHODS " in *" skel "*)
  A="--tag aug_skel --v5 --n $N --lm dgemma --gens dgemma"
  D="data/synth/skel_aug_skel/gsm8k/n$N"
  step "skel skeleton (keep up to $MAXK)"
  $GPY scripts/skeleton_gen.py skeleton $A --plan gsm8k_n10000.jsonl --cand 4 --repair 2 --batch-size 16 \
      --lenient-json --keep-all --chunk 192 --max-kept "$MAXK"
  NSK=$(lines "$D/skeleton.jsonl"); step "skel skeletons kept: $NSK"
  [ "$(lines "$D/write_dgemma.jsonl")" = "$NSK" ] || { step "skel write"; $GPY scripts/skeleton_gen.py write --gen dgemma $A --relations; }
  [ "$(lines "$D/verify_dgemma.jsonl")" = "$NSK" ] || { step "skel verify"; $GPY scripts/skeleton_gen.py verify $A; }
  [ -f "$D/annotate_dgemma.jsonl" ] || { step "skel annotate (verified only)"; $GPY scripts/skeleton_gen.py annotate --gen dgemma $A --verified-only --resample 3; }
  step "skel select"; $GPY scripts/skeleton_gen.py select $A --size "$N"
  students skel "$D/train_dgemma.jsonl"
;; esac
step done

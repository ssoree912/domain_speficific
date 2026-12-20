#!/usr/bin/env bash
# Is ill-posedness the cause of the 3k gap? (docs/LLADA_ONLY_PLAN.md "라벨과 문제 나누기", 2026-12-20, user: start the
# 3k check after the diagnosis; checker = LLaDA; a diagnosis, not a filter arm)
#   pool3k_agree: B 2k + H 1k synthetic problems whose LLaDA re-solve (T 0.7) agrees with their training label (T 0)
#   pool3k_rand:  B 2k + H 1k from the same pool and order, agreement not looked at (control)
# references: mix 3k 17.51 (B1-2 + H1), real questions + LLaDA labels 22.21 (goldq_lladalabel)
#   nohup bash scripts/run_agree_pool_3k.sh > logs/agree_pool_3k.log 2>&1 &     (resumable)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

train_eval() {  # name data
  local NAME=$1 DATA=$2 CKPT="ckpt/$1" OUT="results/student/$1/gsm8k/len1024/out"
  if ls "$OUT"/*/results_*.json >/dev/null 2>&1; then step "$NAME already evaluated"; else
    [ -f "$CKPT/config.json" ] || { step "train $NAME ($(lines "$DATA") rows)"; $SPY scripts/train_student.py --data "$DATA" --out "$CKPT" --seed 43 || return 1; }
    step "eval $NAME"
    PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k || return 1
    rm -rf "$CKPT"
  fi
  step "$NAME lm-eval regex_acc $($SPY -c "import glob, json, sys; f = sorted(glob.glob(sys.argv[1] + '/*/results_*.json'))[-1]; print(round(100 * json.load(open(f))['results']['pangea_gsm8k']['regex_acc,none'], 2))" "$OUT")"
}

while pgrep -f "problem_diagnosis.py solve" >/dev/null; do sleep 300; done
step "diagnosis solves finished; re-solve the pool (LLaDA T 0.7, 256 / 128)"
$SPY scripts/probes/agree_pool_3k.py solve || exit 1
$SPY scripts/probes/agree_pool_3k.py build || exit 1
train_eval pool3k_agree_gsm8k_n3000_s43 data/synth/agree_pool/agree3k.jsonl || exit 1
train_eval pool3k_rand_gsm8k_n3000_s43 data/synth/agree_pool/rand3k.jsonl || exit 1
$SPY scripts/probes/paired_1k.py pool3k_rand_gsm8k_n3000_s{s} pool3k_agree_gsm8k_n3000_s{s} aug3k_b2kh1k_gsm8k_n3000_s{s} \
  goldq_lladalabel_gsm8k_n3000_s{s} --seeds 43
step done

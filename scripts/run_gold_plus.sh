#!/usr/bin/env bash
# Two checks on the gap to real data (docs/LLADA_ONLY_PLAN.md "실제 GSM8K와 비교", 2026-12-17, user approved; the 10k
# extension of the general-data arm is stopped for these):
# 1. real + synthetic: gold 7k + the 7k mix (B 2k + M2p95h 5k), one student. Does synthetic data add anything when
#    the real data is there (gold 7k = 26.69)?
# 2. LLaDA label accuracy: the LLaDA labeler (same setup as every chunk) on the first 500 gold problems, answers
#    compared with GSM8K's (scripts/probes/label_accuracy.py).
#   nohup bash scripts/run_gold_plus.sh > logs/gold_plus.log 2>&1 &     (resumable)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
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

mix() {  # name in1 in2 ...: the chunks concatenated (exact duplicate questions dropped), then the student
  local NAME=$1; shift
  local DATA="data/synth/scale/$NAME.jsonl"
  mkdir -p data/synth/scale
  [ -s "$DATA" ] || $SPY - "$DATA" "$@" <<'EOF'
import json, sys
out, *ins = sys.argv[1:]
seen, rows, dup = set(), [], 0
for p in ins:
    for l in open(p):
        r = json.loads(l)
        k = r["instruction"].strip().lower()
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        rows.append(r)
with open(out, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[concat] {len(rows)} rows ({dup} duplicates dropped) -> {out}", flush=True)
EOF
  train_eval "$NAME" "$DATA"
}

mix "aug14k_gold7k_b2kh5k_gsm8k_n14000_s43" data/train/gsm8k/gold_n7000.jsonl \
  data/synth/scale/aug7k_b2kh5k_gsm8k_n7000_s43.jsonl || exit 1
D=data/synth/aug_naive_goldlabel/gsm8k/n500
[ -s $D/questions.jsonl ] || $SPY scripts/probes/label_accuracy.py prep --n 500 || exit 1
step "label 500 gold problems (LLaDA 256 / 128)"
$SPY scripts/baselines_gen.py naive --n 500 --tag goldlabel --lm llada --label-len 256 --label-steps 128 --over 0 || exit 1
$SPY scripts/probes/label_accuracy.py score --n 500
step done

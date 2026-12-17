#!/usr/bin/env bash
# Labels vs problems (docs/LLADA_ONLY_PLAN.md "실제 GSM8K와 비교", 2026-12-17, user approved option 1).
# The mix trails real data from 3k (mix 3k 17.51, gold 3k 19.86). Real questions with LLaDA labels split the gap:
#   goldq_lladalabel 3k: the first 3,200 gold problems labeled by LLaDA as every synthetic chunk (256 / 128, T 0, no
#                        answer check), the first 3,000 with an answer
#   goldq_goldlabel  3k: the same 3,000 problems with their GSM8K solutions (gold 3k itself drops none, so this
#                        removes the selection by "LLaDA stated an answer")
# near goldq_goldlabel -> labels are not the gap, the synthetic problems are; near the mix -> the labels are.
#   nohup bash scripts/run_goldq_lladalabel.sh > logs/goldq_lladalabel.log 2>&1 &     (resumable)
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

D=data/synth/aug_naive_goldlabel/gsm8k/n3000
[ -s $D/questions.jsonl ] || $SPY scripts/probes/label_accuracy.py prep --n 3000 --count 3200 --reuse 500 || exit 1
step "label $(lines $D/questions.jsonl) gold problems ($(lines $D/annotate.jsonl) done; LLaDA 256 / 128)"
$SPY scripts/baselines_gen.py naive --n 3000 --tag goldlabel --lm llada --label-len 256 --label-steps 128 --over 0 || exit 1
$SPY scripts/probes/label_accuracy.py score --n 3000
SAME=data/train/gsm8k/gold_same_as_goldlabel_n3000.jsonl
$SPY - $D/train.jsonl $SAME <<'PY'
import json, sys
src, out = sys.argv[1:]
gold = {r["uid"]: r for r in map(json.loads, open("data/train/gsm8k/gold_n7000.jsonl"))}
rows = [gold[json.loads(l)["uid"]] for l in open(src)]
with open(out, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[same] {len(rows)} problems with their GSM8K solutions -> {out}")
PY
train_eval goldq_lladalabel_gsm8k_n3000_s43 $D/train.jsonl || exit 1
train_eval goldq_goldlabel_gsm8k_n3000_s43 $SAME || exit 1
step done

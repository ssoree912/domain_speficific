#!/usr/bin/env bash
# S1: the student trained on the 100 seeds alone (no augmentation), same protocol as the 1k students
# (Llama-3.2-1B, lr 1e-5, batch 64, 3 epochs, seed 43), scored by lm-eval regex_acc.
# Data: data/seeds/gsm8k_sft_gold_format.jsonl = the seed solutions ending "The answer is: N", like gold_n1000.jsonl.
# With 100 rows and batch 64 this is 6 optimizer steps (the 1k students get 47).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
SEED="${SEED:-43}"; NAME="S1_seed100_gsm8k_s$SEED"; CKPT="ckpt/$NAME"; OUT="results/student/$NAME/gsm8k/len1024/out"
step() { echo "[$(date '+%F %T')] $*"; }
[ -s data/seeds/gsm8k_sft_gold_format.jsonl ] || $SPY - <<'EOF'
import json
with open("data/seeds/gsm8k_sft_gold_format.jsonl", "w") as fh:
    for l in open("data/seeds/gsm8k.jsonl"):
        s = json.loads(l)
        body = s["answer"].rpartition("####")[0].strip()
        fh.write(json.dumps({"uid": s["id"], "instruction": s["question"].strip(),
                             "output": body + "\nThe answer is: " + s["gold"]}, ensure_ascii=False) + "\n")
EOF
if ! ls "$OUT"/*/results_*.json >/dev/null 2>&1; then
  [ -f "$CKPT/config.json" ] || { step "train $NAME"; $SPY scripts/train_student.py --data data/seeds/gsm8k_sft_gold_format.jsonl --out "$CKPT" --seed "$SEED"; }
  step "eval $NAME"
  PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k
  rm -rf "$CKPT"
fi
step "$NAME lm-eval regex_acc $($SPY -c "import glob, json, sys; f = sorted(glob.glob(sys.argv[1] + '/*/results_*.json'))[-1]; print(round(100 * json.load(open(f))['results']['pangea_gsm8k']['regex_acc,none'], 2))" "$OUT")"

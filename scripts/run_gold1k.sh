#!/usr/bin/env bash
# Ceiling at n = 1000: real GSM8K train (seeds excluded; first 500 = gold_n500), 3 epochs, seed 42.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
NAME=gold_gsm8k_n1000_s42; CKPT=ckpt/$NAME; OUT=results/student/$NAME/gsm8k/len1024/out
echo "[$(date '+%F %T')] train $NAME"; $SPY scripts/train_student.py --data data/train/gsm8k/gold_n1000.jsonl --out $CKPT --seed 42
echo "[$(date '+%F %T')] eval $NAME"; PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME=$NAME bash scripts/run_student_eval.sh gsm8k
$SPY scripts/pangea_parse.py $OUT; rm -rf $CKPT; echo "[$(date '+%F %T')] done"

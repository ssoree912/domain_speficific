#!/usr/bin/env bash
# General data at scale, second try (docs/LLADA_ONLY_PLAN.md 3, 2026-12-08). B 1k + M2 1k lost to B 2k (13.65 vs
# 16.68) and M2's problems were B's stories with new names; M2p95h (profile passages, seed canvas rho 0.95, "at
# least three calculation steps") writes new stories from the passage (passage use 0.62, seed story 0.12) with B's
# share of <= 2-line solutions (0.48 vs 0.47) in the 128 probe.
#   1. M2p95h 1k   the same pipeline as M2 1k (run_method_1k.sh: 1,600 prompts, filter, keep 1,100, LLaDA labels)
#                  -> aug1k_naivelladam2p95h_gsm8k_n1000_s43
#   2. mixed 2k    B 1k + M2p95h 1k  -> aug2k_lladab2m2p95h_gsm8k_n2000_s43, against B 2k (16.68)
#   nohup bash scripts/run_m2p95h_2k.sh > logs/m2p95h_2k.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
step() { echo "[$(date '+%F %T')] $*"; }

step "1. M2p95h 1k"
LM=llada NGEN=1600 KEEP=1100 BS=16 SPEC="llada_M2p95h:mat=1,b_rho=0.95,mplan=1,hard=1" TAG=lladam2p95h \
  LABEL_LM=llada LABEL_ARGS="--label-len 256 --label-steps 128" bash scripts/run_method_1k.sh \
  || { step "M2p95h 1k failed"; exit 1; }

step "2. mixed 2k: B 1k + M2p95h 1k"
B1K=data/synth/aug_naive_lladab2/gsm8k/n1000/train.jsonl
H1K=data/synth/aug_naive_lladam2p95h/gsm8k/n1000/train.jsonl
MIX=data/synth/mix_lladab2_lladam2p95h/gsm8k/n2000/train.jsonl
mkdir -p "$(dirname "$MIX")"
[ -s "$MIX" ] || $SPY - "$MIX" "$B1K" "$H1K" <<'EOF'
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
NAME=aug2k_lladab2m2p95h_gsm8k_n2000_s43; CKPT="ckpt/$NAME"; OUT="results/student/$NAME/gsm8k/len1024/out"
if ! ls "$OUT"/*/results_*.json >/dev/null 2>&1; then
  [ -f "$CKPT/config.json" ] || { step "train $NAME ($(wc -l < "$MIX") rows)"; $SPY scripts/train_student.py --data "$MIX" --out "$CKPT" --seed 43 || exit 1; }
  step "eval $NAME"
  PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k || exit 1
  rm -rf "$CKPT"
fi
step "$NAME lm-eval regex_acc $($SPY -c "import glob, json, sys; f = sorted(glob.glob(sys.argv[1] + '/*/results_*.json'))[-1]; print(round(100 * json.load(open(f))['results']['pangea_gsm8k']['regex_acc,none'], 2))" "$OUT")"
step done

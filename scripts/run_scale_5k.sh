#!/usr/bin/env bash
# Scaling to 5k: after B 2k, is it better to add more B (seed only) or general-data problems (M2p95h)?
# (docs/LLADA_ONLY_PLAN.md 3, 2026-12-10). The user's thesis: seed-only data repeats the same types as it grows, so
# general-domain data should help at scale. At 2k, B 1k + M2p95h 1k = 15.77 < B 2k = 16.68 (n.s.).
#
# Data in 1k chunks, each made as before (LLaDA generation, filter_questions.py, LLaDA labels 256 / 128, first 1,000):
#   B  chunks: 1 = aug_naive_lladab2 (uids 0-1599), 2 = lladab2x (1600-3199), 3-5 = lladab2x3..x5 (1,600 prompts each)
#   H  chunks (M2p95h): 1 = aug_naive_lladam2p95h (uids 0-1599), 2-3 = lladam2p95hx2..x3 (1,300 prompts each: 91%
#      pass the filter; passages from material_plan_profile.jsonl extended with --pool-n 1600)
# Students (Llama-3.2-1B, seed 43, lm-eval regex_acc), in this order so each size finishes as soon as it can:
#   3k  B 2k + H 1k (now)       | B 3k  (after B chunk 3)
#   4k  B 2k + H 2k (H chunk 2) | B 4k  (B chunk 4)
#   5k  B 2k + H 3k (H chunk 3) | B 5k  (B chunk 5)
#   nohup bash scripts/run_scale_5k.sh > logs/scale_5k.log 2>&1 &     (resumable: finished steps are skipped)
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

chunk() {  # tag start n spec: generate prompts start..start+n-1, filter, keep 1,100, label, first 1,000 with an answer
  local TAG=$1 START=$2 N=$3 SPEC=$4 D="data/synth/aug_naive_$1/gsm8k/n1000"
  [ "$(lines "$D/train.jsonl")" -ge 1000 ] && { step "$TAG ready"; return 0; }
  mkdir -p "$D"
  if [ "$(lines "$D/questions.jsonl")" -eq 0 ]; then
    if [ "$(lines "$D/questions_raw.jsonl")" -eq 0 ]; then
      step "$TAG: generate $N ($SPEC, uids $START-$((START + N - 1)))"
      $SPY scripts/probes/llada_diversity_methods.py --start "$START" --n "$((START + N))" --batch-size 16 \
        --spec "$SPEC" --out "$D/questions_raw.jsonl" || return 1
    fi
    step "$TAG: filter $(lines "$D/questions_raw.jsonl"), keep 1100"
    $EPY scripts/probes/filter_questions.py --inp "$D/questions_raw.jsonl" --out "$D/questions.jsonl" --keep 1100 || return 1
  fi
  step "$TAG: label $(lines "$D/questions.jsonl") (LLaDA 256 / 128)"
  $SPY scripts/baselines_gen.py naive --n 1000 --tag "$TAG" --lm llada --label-len 256 --label-steps 128 --over 0 || return 1
}

B=data/synth/aug_naive_lladab2/gsm8k/n1000/train.jsonl
BX=data/synth/aug_naive_lladab2x/gsm8k/n1000/train.jsonl
H=data/synth/aug_naive_lladam2p95h/gsm8k/n1000/train.jsonl
t() { echo "data/synth/aug_naive_$1/gsm8k/n1000/train.jsonl"; }
BS="llada_B2:b_rho=0.85"
HS="llada_M2p95h:mat=1,b_rho=0.95,mplan=1,hard=1"
PLAN=data/synth/probe_methods/material_plan_profile.jsonl

mix aug3k_b2kh1k_gsm8k_n3000_s43 "$B" "$BX" "$H"
chunk lladab2x3 3200 1600 "$BS" && mix aug3k_b3k_gsm8k_n3000_s43 "$B" "$BX" "$(t lladab2x3)"
[ "$(lines $PLAN)" -ge 4200 ] || { step "passage plan has $(lines $PLAN) uids, 4200 needed (material_plan.py --select profile --n 4200 --pool-n 1600)"; exit 1; }
chunk lladam2p95hx2 1600 1300 "$HS" && mix aug4k_b2kh2k_gsm8k_n4000_s43 "$B" "$BX" "$H" "$(t lladam2p95hx2)"
chunk lladab2x4 4800 1600 "$BS" && mix aug4k_b4k_gsm8k_n4000_s43 "$B" "$BX" "$(t lladab2x3)" "$(t lladab2x4)"
chunk lladam2p95hx3 2900 1300 "$HS" && mix aug5k_b2kh3k_gsm8k_n5000_s43 "$B" "$BX" "$H" "$(t lladam2p95hx2)" "$(t lladam2p95hx3)"
chunk lladab2x5 6400 1600 "$BS" && mix aug5k_b5k_gsm8k_n5000_s43 "$B" "$BX" "$(t lladab2x3)" "$(t lladab2x4)" "$(t lladab2x5)"
step done

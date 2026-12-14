#!/usr/bin/env bash
# Scaling from 5k to 10k (docs/LLADA_ONLY_PLAN.md 3, 2026-12-14, user request: PANGEA's experiments start at 10k).
# Same design as scripts/run_scale_5k.sh, continued: at every size K = 6k ... 10k two students,
#   B only:                 B 1k chunks 1 ... K
#   B 2k + general data:    B chunks 1-2 + M2p95h chunks 1 ... K-2
# New chunks, each made as before (LLaDA generation, filter_questions.py, LLaDA labels 256 / 128, first 1,000):
#   B  chunks 6-10 = lladab2x6..x10, 1,600 prompts each, uids 8000-15999
#   H  chunks 4-8  = lladam2p95hx4..x8, 1,300 prompts each, uids 4200-10699; passages: material_plan_profile.jsonl
#      extended to 10,700 uids (material_plan.py --extend: uids 0-4199 unchanged, the new ones from the next unused
#      passages by profile rank, shuffled)
# Order: H4 -> 6k mixed -> B6 -> B 6k -> H5 -> 7k mixed -> ... -> B 10k. About 33 hours per size.
#   nohup bash scripts/run_scale_10k.sh > logs/scale_10k.log 2>&1 &     (waits for run_scale_5k.sh; resumable)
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

while pgrep -f "^bash scripts/run_scale_5k.sh" >/dev/null; do sleep 300; done  # the script itself, not a shell whose command line names it
step "run_scale_5k.sh finished; 10k scaling starts"
PLAN=data/synth/probe_methods/material_plan_profile.jsonl
[ "$(lines $PLAN)" -ge 10700 ] || { step "passage plan has $(lines $PLAN) uids, 10700 needed (material_plan.py --extend)"; exit 1; }
t() { echo "data/synth/aug_naive_$1/gsm8k/n1000/train.jsonl"; }
BS="llada_B2:b_rho=0.85"
HS="llada_M2p95h:mat=1,b_rho=0.95,mplan=1,hard=1"
BTAG=(lladab2 lladab2x lladab2x3 lladab2x4 lladab2x5 lladab2x6 lladab2x7 lladab2x8 lladab2x9 lladab2x10)
HTAG=(lladam2p95h lladam2p95hx2 lladam2p95hx3 lladam2p95hx4 lladam2p95hx5 lladam2p95hx6 lladam2p95hx7 lladam2p95hx8)
for K in 6 7 8 9 10; do
  H=$((K - 2))  # general-data chunks in the mixed set
  chunk "${HTAG[H - 1]}" $((4200 + (H - 4) * 1300)) 1300 "$HS" || exit 1
  ins=("$(t lladab2)" "$(t lladab2x)"); for ((i = 0; i < H; i++)); do ins+=("$(t "${HTAG[i]}")"); done
  mix "aug${K}k_b2kh${H}k_gsm8k_n${K}000_s43" "${ins[@]}" || exit 1
  chunk "${BTAG[K - 1]}" $((8000 + (K - 6) * 1600)) 1600 "$BS" || exit 1
  ins=(); for ((i = 0; i < K; i++)); do ins+=("$(t "${BTAG[i]}")"); done
  mix "aug${K}k_b${K}k_gsm8k_n${K}000_s43" "${ins[@]}" || exit 1
done
step done

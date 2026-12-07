#!/usr/bin/env bash
# Does general-text data keep helping when the data grows, where seed-only data repeats the same types?
# (docs/LLADA_ONLY_PLAN.md 3, 2026-12-07). One GPU, LLaDA only, students Llama-3.2-1B seed 43, lm-eval regex_acc.
#   1. mix 2k     B 1k + M2 (passage + seed canvas) 1k, the existing labeled sets       -> aug2k_lladab2m2_gsm8k_n2000_s43
#   2. B 2k       the control: B 1k + 1k more B from new prompts (uids naive-01600 ...)  -> aug2k_lladab2_gsm8k_n2000_s43
#                 (generate 1,600, filter, keep 1,100, label with LLaDA, first 1,000 with an answer)
#   3. profile    128-prompt probes with passages chosen by closeness to the GSM8K seeds (material_plan.py --select
#                 profile): M2p (seed canvas, rho 0.85), M2p95 (rho 0.95, more room for the passage), M1p (seed in the
#                 prompt); report with the filtered-set metrics and label steps (difficulty)  -> logs/material_profile_report.md
# 1 runs after S1 (run_s1_seed_only.sh); then 3, then 2, one at a time: two LLaDA jobs side by side on the GB10 ran
# at 35 s per problem each against 13 s alone (2026-12-07), slower in total. PART=mix|probes|b2k runs one part.
#   nohup bash scripts/run_scale_2k.sh > logs/scale_2k.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

train_eval() {  # name data seed
  local NAME=$1 DATA=$2 SEED=$3 CKPT="ckpt/$1" OUT="results/student/$1/gsm8k/len1024/out"
  if ls "$OUT"/*/results_*.json >/dev/null 2>&1; then step "$NAME already evaluated"; else
    [ -f "$CKPT/config.json" ] || { step "train $NAME ($(lines "$DATA") rows)"; $SPY scripts/train_student.py --data "$DATA" --out "$CKPT" --seed "$SEED" || return 1; }
    step "eval $NAME"
    PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k || return 1
    rm -rf "$CKPT"
  fi
  step "$NAME lm-eval regex_acc $($SPY -c "import glob, json, sys; f = sorted(glob.glob(sys.argv[1] + '/*/results_*.json'))[-1]; print(round(100 * json.load(open(f))['results']['pangea_gsm8k']['regex_acc,none'], 2))" "$OUT")"
}

concat() {  # out in1 in2: both training sets, exact duplicate questions dropped (the first kept)
  mkdir -p "$(dirname "$1")"
  $SPY - "$@" <<'EOF'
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
}

B1K=data/synth/aug_naive_lladab2/gsm8k/n1000/train.jsonl
M1K=data/synth/aug_naive_lladam2/gsm8k/n1000/train.jsonl

PART="${PART:-all}"
# 1. mix 2k (after S1)
mix() {
while pgrep -f "[r]un_s1_seed_only.sh" >/dev/null; do sleep 60; done
step "1. mix 2k: B 1k + M2 1k"
MIX=data/synth/mix_lladab2_lladam2/gsm8k/n2000/train.jsonl
[ -s "$MIX" ] || concat "$MIX" "$B1K" "$M1K"
train_eval aug2k_lladab2m2_gsm8k_n2000_s43 "$MIX" 43 || step "mix 2k failed"
}

# 2. B 2k control
b2k() {
  local D=data/synth/aug_naive_lladab2x/gsm8k/n1000
  mkdir -p "$D"
  if [ "$(lines "$D/questions.jsonl")" -eq 0 ]; then
    if [ "$(lines "$D/questions_raw.jsonl")" -eq 0 ]; then
      step "2. generate 1,600 more B problems (uids naive-01600 ... naive-03199)"
      $SPY scripts/probes/llada_diversity_methods.py --start 1600 --n 3200 --batch-size 16 \
        --spec "llada_B2:b_rho=0.85" --out "$D/questions_raw.jsonl" || { step "B generation failed"; return 1; }
    fi
    step "2. filter $(lines "$D/questions_raw.jsonl") questions, keep 1100"
    $EPY scripts/probes/filter_questions.py --inp "$D/questions_raw.jsonl" --out "$D/questions.jsonl" --keep 1100 || return 1
  fi
  step "2. label $(lines "$D/questions.jsonl") questions (LLaDA 256 / 128)"
  $SPY scripts/baselines_gen.py naive --n 1000 --tag lladab2x --lm llada --label-len 256 --label-steps 128 --over 0 || return 1
  local B2K=data/synth/aug_lladab2_2k/gsm8k/n2000/train.jsonl
  [ -s "$B2K" ] || concat "$B2K" "$B1K" "$D/train.jsonl"
  train_eval aug2k_lladab2_gsm8k_n2000_s43 "$B2K" 43
}

# 3. profile-passage probes
probes() {
  local REPORT=logs/material_profile_report.md
  [ -s data/synth/probe_methods/material_plan_profile.jsonl ] || $EPY scripts/probes/material_plan.py --select profile --n 1600
  step "3. probes M2p / M2p95 / M1p (profile passages)"
  $SPY scripts/probes/llada_diversity_methods.py --batch-size 16 \
    --spec "llada_M2p:mat=1,b_rho=0.85,mplan=1" --spec "llada_M2p95:mat=1,b_rho=0.95,mplan=1" \
    --spec "llada_M1p:mat=1,seed_prompt=1,mplan=1" || { step "probe generation failed"; return 1; }
  step "3. report"
  {
    echo "# Profile-passage probes ($(date '+%F %T'))"
    $EPY scripts/probes/dllm_diversity_methods.py report --show 3 --only "llada_default,llada_B2,llada_M2,llada_M2p,llada_M2p95,llada_M1p"
    echo; echo "## After the 1k filter"
    $EPY scripts/probes/postfilter_report.py llada_default llada_B2 llada_M2 llada_M2p llada_M2p95 llada_M1p
    echo; echo "## Material use"
    $EPY scripts/probes/material_report.py llada_B2 llada_M2 llada_M2p llada_M2p95 llada_M1p
  } > "$REPORT" 2>&1
  step "3. label self-consistency and steps"
  { echo; echo "## LLaDA label self-consistency and steps"; $SPY scripts/probes/material_label_check.py --n 64 llada_B2 llada_M2 llada_M2p llada_M2p95 llada_M1p; } >> "$REPORT" 2>&1
  step "3. done -> $REPORT"
}

case "$PART" in all|mix) mix ;; esac
case "$PART" in all|probes) probes >> logs/material_profile_probes.log 2>&1; step "3. probes exit $?" ;; esac
case "$PART" in all|b2k) b2k >> logs/scale_b2k.log 2>&1; step "2. B 2k exit $?" ;; esac
step done

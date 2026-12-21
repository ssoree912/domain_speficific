#!/usr/bin/env bash
# WP CFG at 3k (docs/LLADA_ONLY_PLAN.md "CFG로 간격 메우기", 2026-12-21, user chose candidate 1): the mix 3k
# (B 2k + H 1k = 17.51) with only the B 2k remade by WP sentence + WP CFG +1 (probe llada_B2wpcfgI1: answer agreement
# 0.64 -> 0.70, the WP CFG term about +0.06 in three contexts). H 1k (M2p95h) is the same file. Reference: real
# GSM8K questions + LLaDA labels 22.21 (goldq_lladalabel).
# B chunks made exactly as the B 2k (same uids, so the same canvas seeds; filter_questions.py, keep 1,100; LLaDA labels
# 256 / 128; first 1,000 with an answer), only the spec differs:
#   lladab2wpcfg   uids 0-1599      (B: aug_naive_lladab2)
#   lladab2wpcfgx  uids 1600-3199   (B: aug_naive_lladab2x)
# Student Llama-3.2-1B seed 43, lm-eval regex_acc; then paired with mix 3k and goldq_lladalabel.
# No filter on agreement (the user: no post-hoc selection). CFG doubles the forward, so generation takes ~13.5 h per
# chunk (probe: 490 s per batch of 16); labels ~9 h per chunk; student ~3 h. About 48 h in all.
#   nohup bash scripts/run_wpcfg_3k.sh > logs/wpcfg_3k.log 2>&1 &     (resumable: finished steps are skipped)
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

t() { echo "data/synth/aug_naive_$1/gsm8k/n1000/train.jsonl"; }
H=data/synth/aug_naive_lladam2p95h/gsm8k/n1000/train.jsonl
WS="llada_B2wpcfgI1:b_rho=0.85,wp=1,cfg=3,cfg_w=1"
[ "$(lines $H)" -ge 1000 ] || { step "H 1k missing ($H)"; exit 1; }

chunk lladab2wpcfg 0 1600 "$WS" || { step "chunk 1 failed"; exit 1; }
chunk lladab2wpcfgx 1600 1600 "$WS" || { step "chunk 2 failed"; exit 1; }
mix aug3k_b2kwpcfgh1k_gsm8k_n3000_s43 "$(t lladab2wpcfg)" "$(t lladab2wpcfgx)" "$H" || exit 1
$SPY scripts/probes/paired_1k.py aug3k_b2kh1k_gsm8k_n3000_s{s} aug3k_b2kwpcfgh1k_gsm8k_n3000_s{s} \
  goldq_lladalabel_gsm8k_n3000_s{s} --seeds 43
step done

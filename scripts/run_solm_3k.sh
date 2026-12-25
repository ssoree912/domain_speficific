#!/usr/bin/env bash
# (2) + passage at 3k (docs/LLADA_ONLY_PLAN.md "풀이 먼저 캔버스", 2026-12-25, user approved "② + 문단 2k + H 1k"): the
# mix 3k (B 2k + H 1k = 17.51) with only the B 2k remade by the solution-first canvas with the uid's general passage
# (probe llada_sol1pM, 332 prompts: broken text 0.009 (B 0.039), >= 4 calculation lines 0.38 (real 0.39, B 0.20), has a
# sibling > 0.8 0.36 (B 0.50); answer agreement 0.66 (B 0.71, real 0.85)). Chains from scripts/probes/sol_chain_fix.py
# (the probe's chain defects fixed: missing last steps, "24 = 24" lines, numbers written as words; distinct chains over
# the 3k uids 0.69 -> 0.86); the probe arms still use llada_diversity_methods.py as it was. H 1k (M2p95h) is the same
# file. References: real GSM8K questions + LLaDA labels 22.21 (goldq_lladalabel), WP CFG 3k 17.29.
# Chunks as the B 2k (same uids, so the same canvas seeds; for uids 0-1599 also the passages of H: same-uid cosine
# > 0.8 between H and llada_sol1pM 0.017, H and B 0.050): generate, filter_questions.py (well-formed, nearest seed
# <= 0.8) keep 1,100, LLaDA labels 256 / 128, first 1,000 with an answer.
#   variant plain (default)  lladasolm     uids 0-1599, lladasolmx     uids 1600-3199
#   variant cfg              lladasolmcfg  / lladasolmcfgx: + chain CFG +1 (probe llada_sol1pMcfg), twice the forward
# Student Llama-3.2-1B seed 43, lm-eval regex_acc; then paired with the mix 3k, the WP CFG 3k and goldq_lladalabel.
# No filter on answer agreement or chain match (the chain's answer is only measured). Probe speed 35.5 s per problem
# (batch 16): ~16 h generation per chunk (cfg about twice), labels ~9 h per chunk, student ~3 h: about 53 h in all.
#   nohup bash scripts/run_solm_3k.sh [plain|cfg] > logs/solm_3k.log 2>&1 &     (resumable: finished steps are skipped)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
VARIANT=${1:-plain}
case $VARIANT in
  plain) TAG=lladasolm;    WS="llada_sol1pM3k:sol=1,solp=1,mat=1,mplan=1,gen=256,steps=256" ;;
  cfg)   TAG=lladasolmcfg; WS="llada_sol1pMcfg3k:sol=1,solp=1,mat=1,mplan=1,cfg=2,cfg_w=1,gen=256,steps=256" ;;
  *) step "variant plain or cfg, not $VARIANT"; exit 1 ;;
esac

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
      $SPY scripts/probes/sol_chain_fix.py --start "$START" --n "$((START + N))" --batch-size 16 \
        --spec "$SPEC" --out "$D/questions_raw.jsonl" | grep -v "it/s\]" || return 1
    fi
    step "$TAG: filter $(lines "$D/questions_raw.jsonl"), keep 1100"
    $EPY scripts/probes/filter_questions.py --inp "$D/questions_raw.jsonl" --out "$D/questions.jsonl" --keep 1100 || return 1
  fi
  step "$TAG: label $(lines "$D/questions.jsonl") (LLaDA 256 / 128)"
  $SPY scripts/baselines_gen.py naive --n 1000 --tag "$TAG" --lm llada --label-len 256 --label-steps 128 --over 0 || return 1
}

t() { echo "data/synth/aug_naive_$1/gsm8k/n1000/train.jsonl"; }
H=data/synth/aug_naive_lladam2p95h/gsm8k/n1000/train.jsonl
[ "$(lines $H)" -ge 1000 ] || { step "H 1k missing ($H)"; exit 1; }
MIX=aug3k_${TAG#llada}2kh1k_gsm8k_n3000_s43

step "variant $VARIANT: $WS"
chunk "$TAG" 0 1600 "$WS" || { step "chunk 1 failed"; exit 1; }
chunk "${TAG}x" 1600 1600 "$WS" || { step "chunk 2 failed"; exit 1; }
mix "$MIX" "$(t "$TAG")" "$(t "${TAG}x")" "$H" || exit 1
$SPY scripts/probes/paired_1k.py aug3k_b2kh1k_gsm8k_n3000_s{s} "${MIX%_s43}_s{s}" aug3k_b2kwpcfgh1k_gsm8k_n3000_s{s} \
  goldq_lladalabel_gsm8k_n3000_s{s} --seeds 43
step done

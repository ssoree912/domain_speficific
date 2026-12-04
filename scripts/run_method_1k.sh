#!/usr/bin/env bash
# 1k students for one diffusion-native diversity method (docs/DLLM_SKELETON.md 10).
# The same 1,250 Naive prompts (uid -> three seed examples) as data/synth/aug_naive/gsm8k/n1000, generated with the
# method by DiffusionGemma, labeled by DiffusionGemma with the PANGEA prompt once (baselines_gen.py), first 1,000
# with a final answer. So the only difference from Naive dLLM (1k: 12.56) is the sampler.
#   SPEC="B1:b_rho=0.6" TAG=b1 nohup bash scripts/run_method_1k.sh > logs/method_1k_b1.log 2>&1 &
#   LM=llada NGEN=1600 KEEP=1100 BS=16 SPEC="llada_B2:b_rho=0.85" TAG=lladab2 ...  (generator LLaDA-8B-Instruct, seed copies
#   and ill-formed problems filtered out; the labeler stays DiffusionGemma)
# Students: Llama-3.2-1B, 3 epochs, seed 43 only (SEEDS to change), named aug1k_naive<TAG>_gsm8k_n1000_s<seed>. Resumable.
# Scored by lm-eval alone (regex_acc); PARSE=1 adds the Qwen answer parser.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
GPY=~/.conda/envs/diffgemma/bin/python
SPY=~/.conda/envs/future-dllm/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${SPEC:?SPEC=NAME:key=val,...}" "${TAG:?TAG=short name}"
SEEDS="${SEEDS-43}"  # one student, seed 43 (2026-12-04); SEEDS="42 43 44" for three, SEEDS="" = labels only
D="data/synth/aug_naive_$TAG/gsm8k/n1000"
step() { echo "[$(date '+%F %T')] $*"; }
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

# Score: lm-eval's own rule-based score, regex_acc of the PANGEA GSM8K task (no second model, 2026-12-04).
# PARSE=1 also runs PANGEA's LLM answer parser (pangea_parse.py, Qwen2.5-7B -> pangea_acc_*.json, the old main score).
train_eval() {  # name data seed
  local NAME=$1 DATA=$2 SEED=$3 CKPT="ckpt/$1" OUT="results/student/$1/gsm8k/len1024/out"
  if ls "$OUT"/*/results_*.json >/dev/null 2>&1; then step "$NAME already evaluated"; else
    [ -f "$CKPT/config.json" ] || { step "train $NAME ($(lines "$DATA") rows)"; $SPY scripts/train_student.py --data "$DATA" --out "$CKPT" --seed "$SEED"; }
    step "eval $NAME"
    PY=$SPY MODEL_PATH="$ROOT/$CKPT" MODEL_NAME="$NAME" bash scripts/run_student_eval.sh gsm8k
    rm -rf "$CKPT"
  fi
  if [ -n "${PARSE:-}" ] && ! ls "$OUT"/*/pangea_acc_* >/dev/null 2>&1; then $SPY scripts/pangea_parse.py "$OUT"; fi
  step "$NAME lm-eval regex_acc $($SPY -c "import glob, json, sys; f = sorted(glob.glob(sys.argv[1] + '/*/results_*.json'))[-1]; print(round(100 * json.load(open(f))['results']['pangea_gsm8k']['regex_acc,none'], 2))" "$OUT")"
}

EPY=/root/.venvs/embed/bin/python
NGEN="${NGEN:-1250}"   # prompts to generate from (LLaDA: past 1,250 new Naive prompts are added)
# KEEP=N: generate into questions_raw.jsonl, drop ill-formed problems and seed copies (filter_questions.py), label
# the first N that pass
RAW="$D/questions.jsonl"; [ -n "${KEEP:-}" ] && RAW="$D/questions_raw.jsonl"
if [ "$(lines "$D/questions.jsonl")" -eq 0 ]; then
  if [ "$(lines "$RAW")" -eq 0 ]; then
    step "generate $SPEC (${LM:-dgemma}, $NGEN prompts)"
    if [ "${LM:-dgemma}" = llada ]; then
      $SPY scripts/probes/llada_diversity_methods.py --n "$NGEN" --batch-size "${BS:-8}" --spec "$SPEC" --out "$RAW"
    else
      $GPY scripts/probes/dllm_diversity_methods.py gen --n "$NGEN" --spec "$SPEC" --out "$RAW"
    fi
  fi
  if [ -n "${KEEP:-}" ]; then
    step "filter $RAW ($(lines "$RAW") questions), keep $KEEP"
    $EPY scripts/probes/filter_questions.py --inp "$RAW" --out "$D/questions.jsonl" --keep "$KEEP"
  fi
fi
[ -n "${GEN_ONLY:-}" ] && { step "GEN_ONLY: questions ready, no labels"; exit 0; }
# LABEL_LM=llada: LLaDA labels its own questions (LLaDA-only pipeline, docs 10.11), LABEL_ARGS="--label-len 256 --label-steps 128"
LABEL_LM="${LABEL_LM:-dgemma}"; LPY=$GPY; [ "$LABEL_LM" = llada ] && LPY=$SPY
step "label ($(lines "$D/questions.jsonl") questions, $LABEL_LM ${LABEL_ARGS:-})"
# never top up (a top-up would use the stock sampler): --over 1.0 with 1,250 questions, --over 0 after a filter
$LPY scripts/baselines_gen.py naive --n 1000 --tag "$TAG" --lm "$LABEL_LM" ${LABEL_ARGS:-} \
  --over "$([ -n "${KEEP:-}" ] && echo 0 || echo 1.0)"
for SEED in $SEEDS; do train_eval "aug1k_naive${TAG}_gsm8k_n1000_s$SEED" "$D/train.jsonl" "$SEED"; done
step done

#!/usr/bin/env bash
# LLaDA-only pipeline, step 2 (docs/DLLM_SKELETON.md 10.11): after step 1 (run_llada_only_a.sh) has made both question sets.
# LLaDA labels its own questions at canvas 256 / 128 steps, temperature 0 (label check on 48 seeds: 0.875 correct,
# the same as 384/192 at half the time; 256/64: 0.646), loose final-answer parser.
#   1. label B (seed canvas, rho 0.85)                                   -> logs/llada_only_b2.log
#   2. B students (3)  ||  label Naive-LLaDA                             -> logs/llada_only_naive.log
#   3. Naive-LLaDA student (seed 43, run_method_1k.sh default)  ||  ablation probes (docs 10.10) -> logs/ablation_probes.log
#   nohup bash scripts/run_llada_only_step2.sh > logs/llada_only_step2.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
step() { echo "[$(date '+%F %T')] $*"; }
export LM=llada KEEP=1100 LABEL_LM=llada LABEL_ARGS="--label-len 256 --label-steps 128"
B2=(env SPEC="llada_B2:b_rho=0.85" TAG=lladab2 bash scripts/run_method_1k.sh)
NV=(env SPEC="llada_naive:" TAG=lladanaive bash scripts/run_method_1k.sh)

step "waiting for step 1"
until grep -q "stage A exit" logs/llada_only_a.log 2>/dev/null; do
  pgrep -f "[r]un_llada_only_a.sh" >/dev/null || { step "step 1 is not running and did not finish: stop"; exit 1; }
  sleep 60
done
[ -s data/synth/aug_naive_lladanaive/gsm8k/n1000/questions.jsonl ] || { step "no Naive-LLaDA questions: stop"; exit 1; }
step "1. label B"
SEEDS="" "${B2[@]}" >> logs/llada_only_b2.log 2>&1 || { step "label B failed"; exit 1; }
step "2. B students || label Naive-LLaDA"
"${B2[@]}" >> logs/llada_only_b2.log 2>&1 & P1=$!
SEEDS="" "${NV[@]}" >> logs/llada_only_naive.log 2>&1; R2=$?
wait $P1; step "B students exit $?, label Naive-LLaDA exit $R2"
[ $R2 -eq 0 ] || exit 1
step "3. Naive-LLaDA students || ablation probes"
"${NV[@]}" >> logs/llada_only_naive.log 2>&1 & P1=$!
NOWAIT=1 bash scripts/run_ablation_probes.sh >> logs/ablation_probes.log 2>&1
wait $P1; step "Naive-LLaDA students exit $?"
step done

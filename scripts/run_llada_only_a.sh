#!/usr/bin/env bash
# LLaDA-only pipeline, step 1 (docs/DLLM_SKELETON.md 10.11): LLaDA writes and labels, no second model.
#   1. label check: LLaDA labels 48 seed problems (gold known) at three canvas settings -> logs/llada_label_check.md
#   2. Naive-LLaDA questions: the same 1,600 Naive prompts with LLaDA's stock sampler (all-mask start canvas),
#      the same filter, 1,100 kept, no labels yet -> data/synth/aug_naive_lladanaive/gsm8k/n1000/questions.jsonl
# The seed-canvas questions (rho 0.85) are already in data/synth/aug_naive_lladab2/gsm8k/n1000/questions.jsonl.
# Step 2 (after the label setting is chosen): LLaDA labels both sets, 3 students each, ablation probes.
#   nohup bash scripts/run_llada_only_a.sh > logs/llada_only_a.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }

step "label check"
$SPY scripts/probes/llada_label_check.py --n 48 --cfg 256/128 --cfg 384/192 --cfg 256/64 > logs/llada_label_check.md 2>&1
step "label check exit $?"
step "Naive-LLaDA questions"
LM=llada NGEN=1600 KEEP=1100 BS=16 GEN_ONLY=1 SPEC="llada_naive:" TAG=lladanaive bash scripts/run_method_1k.sh
step "stage A exit $?"

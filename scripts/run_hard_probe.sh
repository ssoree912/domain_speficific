#!/usr/bin/env bash
# Difficulty probe (docs/LLADA_ONLY_PLAN.md 3, 2026-12-08): problems made from a general passage came out easier than
# B's (solutions with <= 2 calculation lines: B 0.47, M2p95 0.61; real GSM8K 0.30), and B 1k + M2 1k lost to B 2k.
# One arm, 128 prompts: llada_M2p95h = M2p95 (profile passages, seed canvas rho 0.95) with the prompt asking for at
# least three calculation steps (llada_diversity_methods.py hard=1). Judged on passage use (it must stay near 0.60)
# and label calculation lines (it must come near B's), against llada_B2, llada_M2 and llada_M2p95 (already there).
#   nohup bash scripts/run_hard_probe.sh > logs/material_hard_probe.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
REPORT=logs/material_hard_report.md
SETS="llada_B2 llada_M2 llada_M2p95 llada_M2p95h"

step "generate llada_M2p95h"
$SPY scripts/probes/llada_diversity_methods.py --batch-size 16 \
  --spec "llada_M2p95h:mat=1,b_rho=0.95,mplan=1,hard=1" || { step "generation failed"; exit 1; }
step "report"
{
  echo "# Difficulty probe ($(date '+%F %T'))"
  $EPY scripts/probes/dllm_diversity_methods.py report --show 3 --only "${SETS// /,}"
  echo; echo "## After the 1k filter"
  $EPY scripts/probes/postfilter_report.py $SETS
  echo; echo "## Material use"
  $EPY scripts/probes/material_report.py $SETS
} > "$REPORT" 2>&1
step "label self-consistency and steps"
{ echo; echo "## LLaDA label self-consistency and steps"; $SPY scripts/probes/material_label_check.py --n 64 $SETS; } >> "$REPORT" 2>&1
step "done -> $REPORT"

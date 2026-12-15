#!/usr/bin/env bash
# No-block probe (2026-12-15, user: without blocks the seed-canvas problems may come out more diverse).
# LLaDA's main results use pure diffusion (one block); its Instruct model does better on GSM8K with blocks of 32
# because |EOS| padding in SFT makes pure diffusion end answers early (LLaDA paper 3.2, B.4). Our generation used the
# reference example's blocks of 32. Here the same 128 probe prompts are generated with one block of 128 tokens (same
# 64 steps, same canvases: the canvas masks come from the same random stream), for B and M2p95h, and compared with
# the existing block-32 probes: ill-formed / short problems, diversity, seed-D share, passage use, difficulty.
#   nohup bash scripts/run_noblock_probe.sh > logs/noblock_probe.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
REPORT=logs/noblock_report.md
SETS="llada_B2 llada_B2nb llada_M2p95h llada_M2p95hnb"

step "generate llada_B2nb, llada_M2p95hnb (one block of 128)"
$SPY scripts/probes/llada_diversity_methods.py --batch-size 16 \
  --spec "llada_B2nb:b_rho=0.85,blk=128" \
  --spec "llada_M2p95hnb:mat=1,b_rho=0.95,mplan=1,hard=1,blk=128" || { step "generation failed"; exit 1; }
step "report"
{
  echo "# No-block probe ($(date '+%F %T')): nb = one block of 128, others blocks of 32"
  $EPY scripts/probes/dllm_diversity_methods.py report --show 3 --only "${SETS// /,}"
  echo; echo "## After the 1k filter"
  $EPY scripts/probes/postfilter_report.py $SETS
  echo; echo "## Material use"
  $EPY scripts/probes/material_report.py llada_M2p95h llada_M2p95hnb
} > "$REPORT" 2>&1
step "label self-consistency and steps"
{ echo; echo "## LLaDA label self-consistency and steps"; $SPY scripts/probes/material_label_check.py --n 64 $SETS; } >> "$REPORT" 2>&1
step "done -> $REPORT"

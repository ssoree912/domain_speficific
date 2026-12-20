#!/usr/bin/env bash
# Step-level guidance on whole-canvas B (docs/LLADA_ONLY_PLAN.md 10.4): classifier+repulsion (lrdiv) and repulsion-only (div),
# M = 4 candidate moves per step, 128 probe prompts, then LLaDA-space measure and the usual probe reports.
#   nohup bash scripts/run_guided.sh > logs/guided.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
step() { echo "[$(date '+%F %T')] $*"; }
step "train";   $EPY scripts/probes/guided_gen.py train
step "gen";     $SPY scripts/probes/guided_gen.py gen --arms lrdiv,div --m 4 --batch-size 16
step "measure"; $SPY scripts/probes/guided_gen.py measure
step "reports"
NAMES="llada_B2,llada_B2bi,llada_B2lrdiv,llada_B2div,llada_B2glrdiv4,llada_B2gdiv4"
{
  echo "# Step-level guidance on whole-canvas B: probe metrics (128 prompts)"; echo
  echo "## all 128"; echo
  $EPY scripts/probes/dllm_diversity_methods.py report --only "$NAMES,llada_default" --show 3 2>/dev/null | grep -vE "^\s*$"
  echo; echo "## after the 1k filter (postfilter_report.py)"; echo
  $EPY scripts/probes/postfilter_report.py llada_B2 llada_B2bi llada_B2lrdiv llada_B2div llada_B2glrdiv4 llada_B2gdiv4 2>/dev/null
  echo; echo "## LLaDA-space and lexical skews (guided/measure.md)"; echo; cat data/synth/probe_methods/guided/measure.md
} > logs/guided_report.md
step "done"

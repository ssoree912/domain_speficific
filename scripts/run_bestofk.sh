#!/usr/bin/env bash
# Coverage-guided best-of-k on the B canvas (docs/LLADA_ONLY_PLAN.md 10절): 4 new B candidates per probe prompt, LLaDA
# discriminative-dim features, five selection rules, then the usual probe reports.
#   nohup bash scripts/run_bestofk.sh > logs/bestofk.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
step() { echo "[$(date '+%F %T')] $*"; }
step "gen";     $SPY scripts/probes/bestofk.py gen --batch-size 16
step "embed";   $SPY scripts/probes/bestofk.py embed
step "select";  $EPY scripts/probes/bestofk.py select
step "measure"; $SPY scripts/probes/bestofk.py measure
step "reports"
NAMES="llada_B2,llada_B2cov,llada_B2covF,llada_B2real,llada_B2div,llada_B2rand,llada_B2lr,llada_B2lrdiv,llada_B2knn,llada_B2knndiv"
{
  echo "# Best-of-k on the B canvas: probe metrics (128 prompts)"; echo
  echo "## all 128"; echo
  $EPY scripts/probes/dllm_diversity_methods.py report --only "$NAMES,llada_default" 2>/dev/null | grep -E "^\||^n =|^real|^realism|^coverage"
  echo; echo "## after the 1k filter (postfilter_report.py)"; echo
  $EPY scripts/probes/postfilter_report.py llada_B2 llada_B2cov llada_B2covF llada_B2real llada_B2div llada_B2rand 2>/dev/null
  echo; echo "## LLaDA-space (bestofk/measure.md)"; echo; cat data/synth/probe_methods/bestofk/measure.md
  echo; echo "## selection summary"; echo; cat data/synth/probe_methods/bestofk/select_summary.json
} > logs/bestofk_report.md
step "done"

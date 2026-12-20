#!/usr/bin/env bash
# Best-of-5 on the M2 canvas + Llama solver filter (docs/LLADA_ONLY_PLAN.md 10.8): does "M2 x best-of-5 + well-posed filter"
# beat llada_B2lrdiv on well-posedness, distinct names and 1k-filter yield at once? Also re-selects the B2 candidates with the
# same filter (fair comparison), and re-measures the gold reference with the majority-of-5 solver.
#   nohup bash scripts/run_bestofk_m2.sh > logs/bestofk_m2.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
BK=data/synth/probe_methods/bestofk
step() { echo "[$(date '+%F %T')] $*"; }
step "gen M2 candidates";  $SPY scripts/probes/bestofk.py gen --mat 1 --batch-size 16
step "embed M2";           $SPY scripts/probes/bestofk.py embed --mat 1
step "solver labels M2";   $SPY scripts/probes/solve_check.py --cands $BK/cands_M2.jsonl --labels $BK/solve_M2.json --k 5
step "solver labels B2";   $SPY scripts/probes/solve_check.py --cands $BK/cands.jsonl --labels $BK/solve_B2.json --k 5
step "solver gold ref";    $SPY scripts/probes/solve_check.py --sets gold,llada_default --k 5
step "select B2";          $EPY scripts/probes/bestofk.py select --mat 0
step "select M2";          $EPY scripts/probes/bestofk.py select --mat 1
step "measure";            $SPY scripts/probes/bestofk.py measure --mat 0; $SPY scripts/probes/bestofk.py measure --mat 1
step "reports"
B="llada_B2,llada_B2rand,llada_B2lrdiv,llada_B2srand,llada_B2slrdiv"
M="llada_M2,llada_M2rand,llada_M2div,llada_M2lr,llada_M2lrdiv,llada_M2srand,llada_M2slrdiv"
{
  echo "# M2 x best-of-5 + solver filter: probe metrics (128 prompts)"; echo
  echo "## all 128"; echo
  $EPY scripts/probes/dllm_diversity_methods.py report --only "$B,$M,llada_default" 2>/dev/null | grep -E "^\||^n =|^real|^realism|^coverage"
  echo; echo "## after the 1k filter (postfilter_report.py)"; echo
  $EPY scripts/probes/postfilter_report.py llada_B2 llada_B2lrdiv llada_B2srand llada_B2slrdiv llada_M2 llada_M2rand llada_M2lrdiv llada_M2srand llada_M2slrdiv 2>/dev/null
  echo; echo "## LLaDA-space (bestofk/measure*.md)"; echo; cat $BK/measure.md; echo; cat $BK/measure_M2.md
  echo; echo "## solver labels per candidate (majority of 5)"; echo; echo "### B2"; cat $BK/solve_B2.md; echo; echo "### M2"; cat $BK/solve_M2.md
  echo; echo "### gold / default reference"; cat data/synth/probe_methods/guided/solve5.md
  echo; echo "## selection summaries"; echo; echo "### B2"; cat $BK/select_summary.json; echo; echo "### M2"; cat $BK/select_summary_M2.json
} > logs/bestofk_m2_report.md
step "done"

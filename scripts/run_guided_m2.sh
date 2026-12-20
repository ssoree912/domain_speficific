#!/usr/bin/env bash
# After run_guided.sh: the same step-level guidance on the M2 canvas (general passage as material + B canvas), whole canvas,
# plus the unguided whole-canvas M2 control (docs/LLADA_ONLY_PLAN.md 10.4). Does guidance restore domain fidelity while
# the general material keeps the breadth?
#   nohup bash scripts/run_guided_m2.sh > logs/guided_m2.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
step() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "[r]un_guided.sh" >/dev/null; do sleep 120; done
step "gen M2bi (unguided)"; $SPY scripts/probes/guided_gen.py gen --mat 1 --arms lrdiv --m 1 --batch-size 16
step "gen M2 guided";       $SPY scripts/probes/guided_gen.py gen --mat 1 --arms lrdiv --m 4 --batch-size 16
step "measure"
SETS="llada_B2,llada_B2bi,llada_B2glrdiv4,llada_B2gdiv4,llada_M2,llada_M2bi,llada_M2glrdiv4"
$SPY scripts/probes/guided_gen.py measure --sets "$SETS"
step "reports"
{
  echo "# Step-level guidance on the M2 canvas (general material): probe metrics (128 prompts)"; echo
  echo "## all 128"; echo
  $EPY scripts/probes/dllm_diversity_methods.py report --only "$SETS,llada_default" --show 3 2>/dev/null | grep -vE "^\s*$"
  echo; echo "## after the 1k filter (postfilter_report.py)"; echo
  $EPY scripts/probes/postfilter_report.py llada_B2 llada_B2bi llada_B2glrdiv4 llada_M2 llada_M2bi llada_M2glrdiv4 2>/dev/null
  echo; echo "## LLaDA-space and lexical skews (guided/measure.md)"; echo; cat data/synth/probe_methods/guided/measure.md
} > logs/guided_m2_report.md
step "done"

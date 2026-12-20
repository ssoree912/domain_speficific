#!/usr/bin/env bash
# After run_guided_m2.sh: Global Context Guidance (arXiv 2611.10577) inside LLaDA on the whole-canvas B and M2 decodings, then the
# Llama-3.1-8B solver check (solvability / self-consistency / ill-posed flags) on every probe set of 10절 (docs/LLADA_ONLY_PLAN.md 10.5).
#   nohup bash scripts/run_gcg.sh > logs/gcg.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
step() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "[r]un_guided_m2.sh" >/dev/null; do sleep 120; done
step "calibrate"; $SPY scripts/probes/gcg.py calibrate --n-com 16 --n-infill 256 --batch-size 16
step "gen B2bi_gcg"; $SPY scripts/probes/gcg.py gen --batch-size 16
step "gen M2bi_gcg"; $SPY scripts/probes/gcg.py gen --mat 1 --batch-size 16
step "solve check"
SETS="gold,llada_B2,llada_B2bi,llada_B2bi_gcg,llada_B2glrdiv4,llada_B2gdiv4,llada_B2lrdiv,llada_B2div,llada_M2,llada_M2bi,llada_M2bi_gcg,llada_M2glrdiv4,llada_default"
$SPY scripts/probes/solve_check.py --sets "$SETS" --batch-size 32
step "measure"
$SPY scripts/probes/guided_gen.py measure --sets "llada_B2,llada_B2bi,llada_B2bi_gcg,llada_B2glrdiv4,llada_B2gdiv4,llada_M2,llada_M2bi,llada_M2bi_gcg,llada_M2glrdiv4"
step "reports"
{
  echo "# GCG inside LLaDA + solver check: probe metrics (128 prompts)"; echo
  echo "## calibration"; echo; cat data/synth/probe_methods/gcg/calib.md
  echo; echo "## all 128"; echo
  $EPY scripts/probes/dllm_diversity_methods.py report --only "llada_B2,llada_B2bi,llada_B2bi_gcg,llada_M2,llada_M2bi,llada_M2bi_gcg,llada_default" --show 3 2>/dev/null | grep -vE "^\s*$"
  echo; echo "## after the 1k filter (postfilter_report.py)"; echo
  $EPY scripts/probes/postfilter_report.py llada_B2 llada_B2bi llada_B2bi_gcg llada_B2glrdiv4 llada_M2 llada_M2bi llada_M2bi_gcg llada_M2glrdiv4 2>/dev/null
  echo; echo "## solver check (Llama-3.1-8B-Instruct)"; echo; cat data/synth/probe_methods/guided/solve.md
  echo; echo "## LLaDA-space and lexical skews"; echo; cat data/synth/probe_methods/guided/measure.md
} > logs/gcg_report.md
step "done"

#!/usr/bin/env bash
# After run_gcg.sh: Domain Context Guidance (docs/LLADA_ONLY_PLAN.md 10.6) on B and M2 whole-canvas decodings:
# calibrate (domain heads, target blocks), detect (domain attention vs classifier log-odds along denoising), three guidance
# arms (fixed / adapt / pasta), then solver check and the probe reports.
#   nohup bash scripts/run_dcg.sh > logs/dcg.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
step() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "[r]un_gcg.sh" >/dev/null; do sleep 120; done
for MAT in 0 1; do
  step "calibrate mat=$MAT"; $SPY scripts/probes/dcg.py calibrate --mat $MAT --n 128 --n-com 16 --batch-size 16
  step "detect mat=$MAT";    $SPY scripts/probes/dcg.py detect --mat $MAT --n-com 32 --batch-size 16
  for ARM in fixed adapt pasta; do
    step "gen mat=$MAT arm=$ARM"; $SPY scripts/probes/dcg.py gen --mat $MAT --arm $ARM --batch-size 16
  done
done
step "solve check"
NEW="llada_B2bi_dcgfixed,llada_B2bi_dcgadapt,llada_B2bi_dcgpasta,llada_M2bi_dcgfixed,llada_M2bi_dcgadapt,llada_M2bi_dcgpasta"
$SPY scripts/probes/solve_check.py --sets "gold,llada_B2bi,llada_M2bi,$NEW" --batch-size 32
step "measure"
$SPY scripts/probes/guided_gen.py measure --sets "llada_B2bi,llada_B2bi_gcg,llada_B2glrdiv4,llada_M2bi,llada_M2bi_gcg,llada_M2glrdiv4,$NEW"
step "reports"
{
  echo "# Domain Context Guidance: probe metrics (128 prompts)"; echo
  for MAT in B2 M2; do echo "## calibration $MAT"; echo; cat data/synth/probe_methods/dcg/calib_$MAT.md; echo; echo "## detection $MAT"; echo; cat data/synth/probe_methods/dcg/detect_$MAT.md; echo; done
  echo "## all 128"; echo
  $EPY scripts/probes/dllm_diversity_methods.py report --only "llada_B2bi,llada_B2bi_gcg,llada_M2bi,llada_M2bi_gcg,$NEW,llada_default" --show 3 2>/dev/null | grep -vE "^\s*$"
  echo; echo "## after the 1k filter (postfilter_report.py)"; echo
  $EPY scripts/probes/postfilter_report.py llada_B2bi llada_B2bi_gcg llada_B2glrdiv4 llada_B2bi_dcgfixed llada_B2bi_dcgadapt llada_B2bi_dcgpasta llada_M2bi llada_M2bi_gcg llada_M2glrdiv4 llada_M2bi_dcgfixed llada_M2bi_dcgadapt llada_M2bi_dcgpasta 2>/dev/null
  echo; echo "## solver check (Llama-3.1-8B-Instruct)"; echo; cat data/synth/probe_methods/guided/solve.md
  echo; echo "## LLaDA-space and lexical skews"; echo; cat data/synth/probe_methods/guided/measure.md
} > logs/dcg_report.md
step "done"

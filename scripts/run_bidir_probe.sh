#!/usr/bin/env bash
# After the best-of-k chain: B canvas decoded without semi-AR blocks (1 block / 2 blocks), no guidance, then the probe
# reports against llada_B2 (docs/LLADA_ONLY_PLAN.md 10절).
#   nohup bash scripts/run_bidir_probe.sh > logs/bidir_probe.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
step() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "[r]un_bestofk.sh" >/dev/null; do sleep 60; done
step "gen"; $SPY scripts/probes/bidir_probe.py --batch-size 16
step "reports"
{
  echo "# B canvas without semi-AR blocks: probe metrics (128 prompts)"; echo
  echo "## all 128"; echo
  $EPY scripts/probes/dllm_diversity_methods.py report --only "llada_B2,llada_B2bi,llada_B2b64,llada_default" --show 3 2>/dev/null | grep -vE "^\s*$"
  echo; echo "## after the 1k filter"; echo
  $EPY scripts/probes/postfilter_report.py llada_B2 llada_B2bi llada_B2b64 2>/dev/null
} > logs/bidir_probe_report.md
step "done"

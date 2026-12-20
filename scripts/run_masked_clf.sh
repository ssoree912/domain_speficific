#!/usr/bin/env bash
# After the bidirectional probe: gold-vs-B classifier on masked views (docs/LLADA_ONLY_PLAN.md 10.2 prerequisite).
#   nohup bash scripts/run_masked_clf.sh > logs/masked_clf.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=/root/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
step() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "[r]un_bidir_probe.sh" >/dev/null; do sleep 60; done
step "extract"; $SPY scripts/probes/masked_view_clf.py extract --batch-size 32
step "report";  $EPY scripts/probes/masked_view_clf.py report
step "done"

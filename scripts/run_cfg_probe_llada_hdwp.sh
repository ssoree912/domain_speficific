#!/usr/bin/env bash
# Difficulty sentence + WP CFG (docs/LLADA_ONLY_PLAN.md "CFG로 간격 메우기", 2026-12-21, user approved): one more
# 128-prompt arm on the B canvas, after run_cfg_probe_llada_stack.sh. The HD sentence alone matched real difficulty
# (<= 2 calculation lines 0.46 -> 0.32) at some cost in agreement (0.58); HD CFG overshot (0.24) and broke problems.
# WP sentence + CFG raised agreement (0.64 -> 0.70). Combine: the sentence sets difficulty, WP CFG the one answer.
#   llada_B2hdwpcfgI1   b_rho 0.85, wp=1, hd=1 (both sentences in the prompt), cfg=3 w +1 (only WP masked)
# Then LLaDA label check (T 0 + T 0.7, 128) and the report of all CFG arms (logs/cfg_probe_llada_report.md).
#   nohup bash scripts/run_cfg_probe_llada_hdwp.sh > logs/cfg_probe_llada_hdwp.log 2>&1 &     (resumable)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
NEW=llada_B2hdwpcfgI1
ALL=(llada_B2cfgC1 llada_B2cfgCm05 llada_B2wp llada_B2wpcfgI1 llada_B2cfgP1 llada_B2hd llada_B2hdcfgI1
     llada_B2cfgC1wpI1 $NEW)

# wait for the stacked chain (run_cfg_probe_llada_stack.sh, PID 1530036 started 2026-12-21 06:30). Not kill -0: PID 1
# here does not reap orphans, so a finished chain stays a zombie (state Z) and kill -0 still succeeds
alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
while alive 1530036; do sleep 300; done
step "stacked chain finished; generate $NEW (128 prompts)"
$SPY scripts/probes/llada_diversity_methods.py --n 128 --batch-size 16 \
  --spec "$NEW:b_rho=0.85,wp=1,hd=1,cfg=3,cfg_w=1" || exit 1
step "label check $NEW (LLaDA T 0 + T 0.7, 128)"
$SPY scripts/probes/material_label_check.py --n 128 "$NEW" | grep -v "it/s\]" || exit 1
$EPY scripts/probes/cfg_report.py llada_B2 "${ALL[@]}" > logs/cfg_probe_llada_report.md 2>/dev/null
$EPY scripts/probes/postfilter_report.py llada_B2 "${ALL[@]}" 2>/dev/null | tee -a logs/cfg_probe_llada_report.md
$EPY scripts/probes/agree_by_steps.py >> logs/cfg_probe_llada_report.md 2>/dev/null
cat logs/cfg_probe_llada_report.md
step done

#!/usr/bin/env bash
# Stacked CFG (docs/LLADA_ONLY_PLAN.md "CFG로 간격 메우기", 2026-12-21, user approved): one more 128-prompt arm on the
# B canvas, after run_cfg_probe_llada_hd.sh. The seed canvas sets realism and diversity, the WP sentence + CFG raised
# answer agreement (0.64 -> 0.70) and canvas CFG +1 lowered post-filter real AUC (0.70 -> 0.63) without more seed
# copies, but with lower agreement (0.59). Stack both terms: three branches per step,
#   lc + 1 (lc - lu_seed canvas masked) + 1 (lc - lu_WP masked)
#   llada_B2cfgC1wpI1   b_rho 0.85, wp=1, cfg=2 w +1, cfgb=3 w +1
# Then LLaDA label check (T 0 + T 0.7, 128) and the report of all CFG arms (logs/cfg_probe_llada_report.md).
#   nohup bash scripts/run_cfg_probe_llada_stack.sh > logs/cfg_probe_llada_stack.log 2>&1 &     (resumable)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
NEW=llada_B2cfgC1wpI1
ALL=(llada_B2cfgC1 llada_B2cfgCm05 llada_B2wp llada_B2wpcfgI1 llada_B2cfgP1 llada_B2hd llada_B2hdcfgI1 $NEW)

# wait for the difficulty chain (run_cfg_probe_llada_hd.sh, PID 1524101 started 2026-12-21 03:58). Not kill -0: PID 1
# here does not reap orphans, so a finished chain stays a zombie (state Z) and kill -0 still succeeds
alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
while alive 1524101; do sleep 300; done
step "difficulty chain finished; generate $NEW (128 prompts)"
$SPY scripts/probes/llada_diversity_methods.py --n 128 --batch-size 16 \
  --spec "$NEW:b_rho=0.85,wp=1,cfg=2,cfg_w=1,cfgb=3,cfgb_w=1" || exit 1
step "label check $NEW (LLaDA T 0 + T 0.7, 128)"
$SPY scripts/probes/material_label_check.py --n 128 "$NEW" | grep -v "it/s\]" || exit 1
$EPY scripts/probes/cfg_report.py llada_B2 "${ALL[@]}" > logs/cfg_probe_llada_report.md 2>/dev/null
$EPY scripts/probes/postfilter_report.py llada_B2 "${ALL[@]}" 2>/dev/null | tee -a logs/cfg_probe_llada_report.md
cat logs/cfg_probe_llada_report.md
step done

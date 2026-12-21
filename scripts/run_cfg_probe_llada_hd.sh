#!/usr/bin/env bash
# Difficulty CFG (docs/LLADA_ONLY_PLAN.md "CFG로 간격 메우기", 2026-12-20, user approved): two more 128-prompt arms on
# the B canvas, after run_cfg_probe_llada.sh. The diagnosis found synthetic problems easier than real ones (<= 2
# calculation lines: mix 3k 0.46, real 0.27), and H's "at least three steps" instruction alone did not help (0.52).
#   llada_B2hd       the HD sentence ("at least four calculation steps ...") in the prompt, no CFG (control)
#   llada_B2hdcfgI1  HD sentence + CFG on it (cfg=4: the sentence masked in the unconditional branch), w +1
# Main contrast: llada_B2hdcfgI1 - llada_B2hd (the CFG effect); llada_B2hd - llada_B2 is the sentence alone.
# Then LLaDA label check (T 0 + T 0.7, 128 each) and the report of all CFG arms (logs/cfg_probe_llada_report.md).
#   nohup bash scripts/run_cfg_probe_llada_hd.sh > logs/cfg_probe_llada_hd.log 2>&1 &     (resumable)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
NEW=(llada_B2hd llada_B2hdcfgI1)
ALL=(llada_B2cfgC1 llada_B2cfgCm05 llada_B2wp llada_B2wpcfgI1 llada_B2cfgP1 "${NEW[@]}")

# wait for the first chain (run_cfg_probe_llada.sh, PID 1479987 started 2026-12-20 08:27) to free the GPU. Not kill -0:
# PID 1 here does not reap orphans, so a finished chain stays a zombie (state Z) and kill -0 still succeeds
alive() { local s; s=$(ps -o stat= -p "$1" 2>/dev/null); [ -n "$s" ] && [ "${s:0:1}" != Z ]; }
while alive 1479987; do sleep 300; done
step "first CFG chain finished; generate ${#NEW[@]} difficulty arms (128 prompts)"
$SPY scripts/probes/llada_diversity_methods.py --n 128 --batch-size 16 \
  --spec "llada_B2hd:b_rho=0.85,hd=1" \
  --spec "llada_B2hdcfgI1:b_rho=0.85,hd=1,cfg=4,cfg_w=1" || exit 1
for n in "${NEW[@]}"; do
  step "label check $n (LLaDA T 0 + T 0.7, 128)"
  $SPY scripts/probes/material_label_check.py --n 128 "$n" | grep -v "it/s\]" || exit 1
  $EPY scripts/probes/cfg_report.py llada_B2 "${ALL[@]}" > logs/cfg_probe_llada_report.md 2>/dev/null
done
$EPY scripts/probes/postfilter_report.py llada_B2 "${ALL[@]}" 2>/dev/null | tee -a logs/cfg_probe_llada_report.md
cat logs/cfg_probe_llada_report.md
step done

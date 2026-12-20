#!/usr/bin/env bash
# CFG to close the synthetic-vs-real gap (docs/LLADA_ONLY_PLAN.md "CFG로 간격 메우기", 2026-12-20, user approved).
# 128-prompt probe on the B canvas (rho 0.85, blocks of 32, 64 steps, T 1); llada_B2 (made 12-04) is the baseline.
#   llada_B2cfgC1    canvas CFG, w +1: the kept seed tokens of the canvas masked in the unconditional branch
#   llada_B2cfgCm05  canvas CFG, w -0.5: the seed canvas weakened
#   llada_B2wp       the well-posedness sentence (WP) in the prompt, no CFG (control for the next)
#   llada_B2wpcfgI1  WP sentence + CFG on it, w +1
#   llada_B2cfgP1    whole-prompt CFG, w +1 (LLaDA paper)
# Then every set is labeled by LLaDA at T 0 (as training data) and solved once more at T 0.7 (material_label_check.py,
# 128 each; llada_B2's 64-row check of 12-07 is kept as material_llada_B2.n64_20261207.jsonl), and reported.
#   nohup bash scripts/run_cfg_probe_llada.sh > logs/cfg_probe_llada.log 2>&1 &     (resumable)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
ARMS=(llada_B2cfgC1 llada_B2cfgCm05 llada_B2wp llada_B2wpcfgI1 llada_B2cfgP1)

while pgrep -f "problem_diagnosis.py solve" >/dev/null; do sleep 300; done
step "diagnosis solves finished; generate ${#ARMS[@]} CFG arms (128 prompts)"
$SPY scripts/probes/llada_diversity_methods.py --n 128 --batch-size 16 \
  --spec "llada_B2cfgC1:b_rho=0.85,cfg=2,cfg_w=1" \
  --spec "llada_B2cfgCm05:b_rho=0.85,cfg=2,cfg_w=-0.5" \
  --spec "llada_B2wp:b_rho=0.85,wp=1" \
  --spec "llada_B2wpcfgI1:b_rho=0.85,wp=1,cfg=3,cfg_w=1" \
  --spec "llada_B2cfgP1:b_rho=0.85,cfg=1,cfg_w=1" || exit 1
for n in llada_B2 "${ARMS[@]}"; do
  step "label check $n (LLaDA T 0 + T 0.7, 128)"
  $SPY scripts/probes/material_label_check.py --n 128 "$n" | grep -v "it/s\]" || exit 1
  $EPY scripts/probes/cfg_report.py llada_B2 "${ARMS[@]}" > logs/cfg_probe_llada_report.md 2>/dev/null
done
$EPY scripts/probes/postfilter_report.py llada_B2 "${ARMS[@]}" 2>/dev/null | tee -a logs/cfg_probe_llada_report.md
cat logs/cfg_probe_llada_report.md
step done

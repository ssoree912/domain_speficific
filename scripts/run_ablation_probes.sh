#!/usr/bin/env bash
# Ablation probes on the LLaDA seed-canvas base (docs/DLLM_SKELETON.md 10.10), 128 Naive prompts each, no students.
# Waits until the LLaDA 1k run (logs/method_1k_lladab2.log) is in its student phase: a 1B student and LLaDA fit in
# memory together, while DiffusionGemma labeling + LLaDA might not (and baselines_gen writes its labels only at the end).
#   base (exists)   llada_B2      rho 0.85
#   ablation 1      llada_B75     rho 0.75            llada_B95   rho 0.95
#   ablation 2      llada_B2C     rho 0.85 + batch repulsion (C, lam 10)
#   ablation 3      llada_Bp      B': seed opening + question kept (half masked, digits always masked), new middle
#                   llada_Bp7     the same, 70% of the kept ends masked
#   remasking       llada_B2fix   copy repair: llada_B2 with its 27 seed copies rewritten (llada_B2R, made 2026-12-03)
#                   llada_B2r5    staged release: blocks after the first remask half their kept seed tokens
#                   llada_B2r10   ... all of them
#   AR control      AR_qwen_B85   Qwen2.5-7B-Instruct, the same seed with 85% of its words hidden as ___ in the prompt
#                   AR_qwen_B60   ... 60%
# Then the report (CPU) -> logs/ablation_probe_report.md
#   nohup bash scripts/run_ablation_probes.sh > logs/ablation_probes.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }

if [ -z "${NOWAIT:-}" ]; then  # NOWAIT=1: started by run_llada_only_step2.sh at its student phase
step "waiting for the LLaDA 1k student phase"
until grep -qE "train aug1k_naivelladab2" logs/method_1k_lladab2.log 2>/dev/null; do
  if ! pgrep -f "[r]un_method_1k.sh" >/dev/null; then step "LLaDA 1k run is not running and never reached students: stop"; exit 1; fi
  sleep 60
done
fi
step "LLaDA probes"
$SPY scripts/probes/llada_diversity_methods.py --batch-size 16 \
  --spec "llada_B75:b_rho=0.75" --spec "llada_B95:b_rho=0.95" --spec "llada_B2C:b_rho=0.85,c_lam=10" \
  --spec "llada_Bp:bridge=1,edge_rho=0.5,open_tokens=8" --spec "llada_Bp7:bridge=1,edge_rho=0.7,open_tokens=8" \
  --spec "llada_B2r5:b_rho=0.85,release=0.5" --spec "llada_B2r10:b_rho=0.85,release=1.0"
step "AR control (Qwen2.5-7B)"
$SPY scripts/probes/ar_masked_seed_probe.py --lm qwen --name AR_qwen_B85 --rho 0.85
$SPY scripts/probes/ar_masked_seed_probe.py --lm qwen --name AR_qwen_B60 --rho 0.6
step "report"
$EPY scripts/probes/dllm_diversity_methods.py report --show 3 \
  --only "llada_default,llada_B1,llada_B2,llada_B2fix,llada_B2r5,llada_B2r10,llada_B75,llada_B95,llada_B2C,llada_Bp,llada_Bp7,AR_qwen_B85,AR_qwen_B60,AR_B1,BC1" \
  > logs/ablation_probe_report.md 2>&1
step "report exit $?"

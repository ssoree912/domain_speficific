#!/usr/bin/env bash
# Material + seed probes (docs/DLLM_SKELETON.md 10.13): the same general passage and the same seed D per uid,
# 128 Naive prompts, LLaDA only; the arms differ only in where seed D goes.
#   llada_M1   passage + seed D as a fourth prompt example, canvas all [MASK]          (seed in the prompt)
#   llada_M2   passage + seed D on the canvas, 85% masked (B)                          (seed canvas)
#   llada_M3   passage + seed D's skeleton on the canvas (structure words kept,        (skeleton canvas)
#              names / nouns / verbs / numbers masked)
#   reference  llada_B2 (seed canvas, no passage), llada_default (no seed D, no passage)
# Then: the probe report (real AUC, Vendi, near-dup seed, well-formed), material use (material_report.py), and
# LLaDA label self-consistency on the first 64 problems of each set (material_label_check.py, ~4 h).
# Waits for the ablation probes (run_ablation_probes.sh, started by run_llada_only_step2.sh) unless NOWAIT=1.
#   nohup bash scripts/run_material_probes.sh > logs/material_probes.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
REPORT=logs/material_probe_report.md

if [ -z "${NOWAIT:-}" ]; then
  step "waiting for the ablation probes (logs/ablation_probes.log: report exit)"
  until grep -q "report exit" logs/ablation_probes.log 2>/dev/null; do
    pgrep -f "[r]un_llada_only_step2.sh|[r]un_ablation_probes.sh" >/dev/null || { step "ablation probes not running and not done: stop"; exit 1; }
    sleep 120
  done
fi
[ -s data/synth/probe_methods/material_plan.jsonl ] || $EPY scripts/probes/material_plan.py --n 1600
step "generate M1 / M2 / M3"
$SPY scripts/probes/llada_diversity_methods.py --batch-size 16 \
  --spec "llada_M1:mat=1,seed_prompt=1" --spec "llada_M2:mat=1,b_rho=0.85" --spec "llada_M3:mat=1,skel=1" \
  || { step "generation failed"; exit 1; }
step "report"
{
  echo "# Material + seed probes ($(date '+%F %T'))"
  $EPY scripts/probes/dllm_diversity_methods.py report --show 3 --only "llada_default,llada_B2,llada_M1,llada_M2,llada_M3"
  echo; echo "## Material use"
  $EPY scripts/probes/material_report.py llada_B2 llada_M1 llada_M2 llada_M3
} > "$REPORT" 2>&1
step "label self-consistency"
{ echo; echo "## LLaDA label self-consistency"; $SPY scripts/probes/material_label_check.py --n 64 llada_B2 llada_M1 llada_M2 llada_M3; } >> "$REPORT" 2>&1
step "done -> $REPORT"

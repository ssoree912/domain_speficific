#!/usr/bin/env bash
# Paper-protocol check (docs/LLADA_ONLY_PLAN.md 8절 후속): MMLU single-dimension masking on LLaDA and Llama-3.1-8B-Instruct.
# Full 4096-dim sweeps on high_school_mathematics and high_school_biology (~3.2 h each on LLaDA), candidate sets on three
# more subjects, then the same on the AR model once its download has finished.
#   nohup bash scripts/run_mmlu_critical_dims.sh > logs/mmlu_critical_dims.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
P="/root/.conda/envs/future-dllm/bin/python scripts/probes/mmlu_critical_dims.py"
step() { echo "[$(date '+%F %T')] $*"; }
for M in llada llama; do
  if [ $M = llama ]; then
    while pgrep -f "hf download meta-llama/Llama-3.1-8B-Instruct" >/dev/null; do sleep 60; done
    [ -f model/Llama-3.1-8B-Instruct/config.json ] || { step "llama download missing; stop"; exit 1; }
  fi
  step "$M full sweeps"
  $P sweep --model $M --subject high_school_mathematics
  $P sweep --model $M --subject high_school_biology
  step "$M candidate sets"
  for S in abstract_algebra clinical_knowledge professional_medicine; do $P sweep --model $M --subject $S --dims cands; done
done
$P report > /dev/null
step "done"

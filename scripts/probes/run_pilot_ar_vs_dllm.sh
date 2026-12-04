#!/usr/bin/env bash
# Pilot of the main comparison (docs/DLLM_SKELETON.md 2): the same N*CAND candidates (same plan rows, same k) for
#   dllm  generator DiffusionGemma 26B-A4B-it          checker / labeler Gemma 4 26B-A4B-it
#   ar    generator Gemma 4 26B-A4B-it                 checker / labeler Gemma 4 26B-A4B-it
# skeleton (+2 repair rounds, every passing skeleton kept) -> write (V1: relations in the prompt, free generation)
# -> label (resample 3 against the program answer) -> verify -> report -> select N.
# Output data/synth/skel_pilot_<arm>/gsm8k/n<N>/.
#   nohup bash scripts/probes/run_pilot_ar_vs_dllm.sh > logs/pilot_ar_vs_dllm.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=~/.conda/envs/diffgemma/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N="${N:-32}"; CAND="${CAND:-3}"; ARMS="${ARMS:-ar dllm}"
step() { echo "[$(date '+%F %T')] $*"; }
for ARM in $ARMS; do
  GEN=$([ "$ARM" = dllm ] && echo dgemma || echo gemma4)
  A="--tag pilot_$ARM --v5 --n $N --lm $GEN --check-lm gemma4 --gens $GEN"
  step "$ARM skeleton";  $PY scripts/skeleton_gen.py skeleton $A --cand "$CAND" --repair 2 --batch-size 16 --lenient-json \
                           --keep-all --chunk $((N * CAND))
  step "$ARM write";     $PY scripts/skeleton_gen.py write --gen $GEN $A --relations
  step "$ARM annotate";  $PY scripts/skeleton_gen.py annotate --gen $GEN $A --resample 3
  step "$ARM verify";    $PY scripts/skeleton_gen.py verify $A
  step "$ARM report";    $PY scripts/skeleton_gen.py report $A
  step "$ARM select";    $PY scripts/skeleton_gen.py select $A --size "$N"
done
step done

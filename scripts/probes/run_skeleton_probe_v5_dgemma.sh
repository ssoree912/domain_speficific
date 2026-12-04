#!/usr/bin/env bash
# Skeleton-first probe v5, every model stage on DiffusionGemma 26B-A4B-it (skeleton + repair, consistency
# solve, write, label, verify). Same 384 candidates and settings as run_skeleton_probe_v5.sh (Qwen), plus
# --lenient-json. Sampler: the model card's defaults (canvas 256, <= 48 steps, T 0.8 -> 0.4).
# Output data/synth/skel_v5dgemma/gsm8k/n<N>/. Smaller first look: N=32 CAND=3 (96 candidates).
#   nohup bash scripts/probes/run_skeleton_probe_v5_dgemma.sh > logs/probe_skeleton_v5_dgemma.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=~/.conda/envs/diffgemma/bin/python  # transformers >= 5.8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N="${N:-64}"; CAND="${CAND:-6}"  # candidates = N * CAND (Qwen v5 probe: 64 * 6 = 384)
A="--tag v5dgemma --v5 --n $N --lm dgemma --gens dgemma"
step() { echo "[$(date '+%F %T')] $*"; }
step skeleton;        $PY scripts/skeleton_gen.py skeleton $A --cand "$CAND" --repair 2 --batch-size 16 --lenient-json
step write;           $PY scripts/skeleton_gen.py write --gen dgemma $A
step annotate;        $PY scripts/skeleton_gen.py annotate --gen dgemma $A
step verify;          $PY scripts/skeleton_gen.py verify $A
step report;          $PY scripts/skeleton_gen.py report $A
step select;          $PY scripts/skeleton_gen.py select $A --size "$N"
step done

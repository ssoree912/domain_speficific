#!/usr/bin/env bash
# Write-stage variants on the same skeletons (default: the DiffusionGemma n32 probe), DiffusionGemma writer:
#   V0 free (existing write_dgemma.jsonl)   V1 + relations in the prompt   V2 anchors (budget 36)
#   V3 relations + anchors 36   V4 relations + anchors 64   V5 relations + anchors 36, shuffled phrase order
# then one verify pass (greedy-like solve, DiffusionGemma) over all of them.
#   nohup bash scripts/probes/run_write_variants_dgemma.sh > logs/write_variants_dgemma.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=~/.conda/envs/diffgemma/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N="${N:-32}"
A="--tag v5dgemma --v5 --n $N --lm dgemma"
step() { echo "[$(date '+%F %T')] $*"; }
w() { step "write $1"; $PY scripts/skeleton_gen.py write --gen dgemma $A --variant "$@"; }
w V1 --relations
w V2 --anchor-budget 36
w V3 --relations --anchor-budget 36
w V4 --relations --anchor-budget 64
w V5 --relations --anchor-budget 36 --anchor-order shuffle
step verify; $PY scripts/skeleton_gen.py verify $A --gens dgemma_V1 dgemma_V2 dgemma_V3 dgemma_V4 dgemma_V5
step done

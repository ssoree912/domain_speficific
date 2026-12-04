#!/usr/bin/env bash
# Models for the LLaDA-only pipeline (docs/LLADA_ONLY_PLAN.md), downloaded from the Hugging Face Hub into model/.
# The weights are the stock Hub snapshots (nothing patched locally), so they are downloaded, not shipped.
#   bash scripts/download_models.sh            # LLaDA, Llama-3.2-1B, all-mpnet-base-v2 (~18 GB)
#   EXTRA=1 bash scripts/download_models.sh    # + Qwen2.5-7B (old LLM answer parser) and Dream-v0-Instruct-7B (PANGEA G3)
# Llama-3.2-1B comes from unsloth/Llama-3.2-1B, Unsloth's ungated 16-bit re-upload of Meta's base model, so no
# license approval or token is needed (meta-llama/Llama-3.2-1B is gated). It is what the students used since
# 2026-11-20 (docs/RESULTS_2026-11.md 6).
# PY: a python with huggingface_hub (default: the future-dllm env, else python3).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
PY="${PY:-$HOME/.conda/envs/future-dllm/bin/python}"; [ -x "$PY" ] || PY=python3
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # as in the 2026-11-20 download

get() {  # repo_id local_name [ignore patterns...]
  local REPO=$1 NAME=$2; shift 2
  echo "[models] $REPO -> model/$NAME"
  "$PY" - "$REPO" "model/$NAME" "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, out, ignore = sys.argv[1], sys.argv[2], sys.argv[3:]
snapshot_download(repo_id=repo, local_dir=out, ignore_patterns=ignore or None)
EOF
}

get GSAI-ML/LLaDA-8B-Instruct LLaDA-8B-Instruct          # generator and labeler
get unsloth/Llama-3.2-1B Llama-3.2-1B                      # student (base, not Instruct)
get sentence-transformers/all-mpnet-base-v2 all-mpnet-base-v2 "onnx/*" "openvino/*" "*.bin" "*.h5" "*.msgpack" "*.ot"  # filter, metrics
if [ -n "${EXTRA:-}" ]; then  # not needed for the LLaDA-only pipeline (students are scored by lm-eval alone)
  get Qwen/Qwen2.5-7B-Instruct Qwen2.5-7B-Instruct        # PANGEA's LLM answer parser (PARSE=1, the old main score)
  get Dream-org/Dream-v0-Instruct-7B Dream-v0-Instruct-7B  # PANGEA G3 path
fi
echo "[models] done"

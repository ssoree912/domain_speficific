#!/usr/bin/env bash
# Solution-first canvas probe (docs/LLADA_ONLY_PLAN.md "풀이 먼저 캔버스", 2026-12-24, user approved: formats 1-5, the
# general-passage mix and chain CFG together; more sampling steps). Same 332 prompts for every arm: uids 0-3199 whose
# canvas seed is one of 10 seeds (--only-seeds 10), ~33 siblings per seed, so sibling duplicates show.
#   llada_B2sub     reference: the B problems of the B 2k for those uids (already made, 2 tokens per step)
#   llada_sol1p     (2) the seed's chain with new numbers                       sol=1 solp=1
#   llada_sol1pG    (2) + a writing guide in the labeling prompt's form         sol=1 solp=1 guide=1 (user, 12-24)
#   llada_sol1pM    (2) + the uid's general passage in the prompt (as H)        sol=1 solp=1 mat=1 mplan=1
#                   (moved up to third, user 12-24: does the passage bring back the diversity (2) lost, "Sarah" 53%)
#   llada_sol1      (1) the seed's chain, its own numbers                       sol=1
#   llada_sol1pMcfg (2) + passage + chain CFG +1 (added 12-25, user: the passage arm was best; can chain CFG win
#                   back the chain match it lost and the cross-seed "Sarah has 30 apples" template)
#                                                                               sol=1 solp=1 mat=1 mplan=1 cfg=2 w 1
#   llada_sol3p     (4) new numbers, one input as x, asked for (backward)       sol=3 solp=1
#   llada_sol2      (3) letters for the numbers (operations only)               sol=2
#   llada_B2st1     (5) B with one token per step (the steps effect alone)      b_rho=0.85 steps=128
#   llada_sol1pcfg  (2) + chain CFG +1 (chain masked in the unconditional)      sol=1 solp=1 cfg=2 w 1
# sol arms: canvas 256, one token per step (gen=256 steps=256). Each arm: generate, LLaDA label check (T 0 + T 0.7,
# first 128), report (logs/sol_probe_report.md, rewritten after every arm). An arm whose generated file and label
# check both exist is skipped (resumable).
#   nohup bash scripts/run_sol_probe.sh >> logs/sol_probe.log 2>&1 &
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
SPY=~/.conda/envs/future-dllm/bin/python
EPY=/root/.venvs/embed/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "[$(date '+%F %T')] $*"; }
G=data/synth/probe_methods/gsm8k; LC=data/synth/probe_methods/label_check
S="gen=256,steps=256"
ARMS=("llada_sol1p:sol=1,solp=1,$S" "llada_sol1pG:sol=1,solp=1,guide=1,$S" "llada_sol1pM:sol=1,solp=1,mat=1,mplan=1,$S"
      "llada_sol1:sol=1,$S" "llada_sol1pMcfg:sol=1,solp=1,mat=1,mplan=1,cfg=2,cfg_w=1,$S" "llada_sol3p:sol=3,solp=1,$S" "llada_sol2:sol=2,$S" "llada_B2st1:b_rho=0.85,steps=128"
      "llada_sol1pcfg:sol=1,solp=1,cfg=2,cfg_w=1,$S")
NAMES=(llada_B2sub)
report() { $EPY scripts/probes/sol_report.py "${NAMES[@]}" > logs/sol_probe_report.md 2>/dev/null; }

[ -s $G/llada_B2sub.jsonl ] || { step "llada_B2sub missing"; exit 1; }
if [ ! -s $LC/material_llada_B2sub.jsonl ]; then
  step "label check llada_B2sub (reference)"
  $SPY scripts/probes/material_label_check.py --n 128 llada_B2sub | grep -v "it/s\]" || exit 1
fi
for a in "${ARMS[@]}"; do
  n=${a%%:*}
  if [ -s $G/$n.jsonl ] && [ -s $LC/material_$n.jsonl ]; then
    step "skip $n (done)"; NAMES+=("$n"); continue
  fi
  if [ ! -s $G/$n.jsonl ]; then
    step "generate $n ($a)"
    $SPY scripts/probes/llada_diversity_methods.py --n 3200 --only-seeds 10 --batch-size 16 --spec "$a" | grep -v "it/s\]" || exit 1
  fi
  step "label check $n"
  $SPY scripts/probes/material_label_check.py --n 128 "$n" | grep -v "it/s\]" || exit 1
  NAMES+=("$n")
  report
done
cat logs/sol_probe_report.md
step done

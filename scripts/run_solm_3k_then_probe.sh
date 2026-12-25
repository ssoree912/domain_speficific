#!/usr/bin/env bash
# 2026-12-25: the (2) + passage 3k first (user: "결과 나오면 그 조합으로 3k 준비해줘"), then the rest of the
# solution-first probe (run_sol_probe.sh is resumable: the finished arms are skipped, sol3p onward run as planned).
#   setsid nohup bash scripts/run_solm_3k_then_probe.sh [plain|cfg] > /dev/null 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
bash scripts/run_solm_3k.sh "${1:-plain}" >> logs/solm_3k.log 2>&1
bash scripts/run_sol_probe.sh >> logs/sol_probe.log 2>&1

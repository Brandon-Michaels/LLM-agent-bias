#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${HMDA_RUN_ROOT:=$HOME/scratch/cse8803/hmda_group70_results}"
: "${HMDA_PARENT_RUN:=$HMDA_RUN_ROOT/runs/6fddb9504aa25ccb}"
: "${HMDA_SESSION_HOURS:=7}"
: "${HMDA_WORKERS:=32}"
: "${HMDA_BATCH_TOKENS:=4096}"
export HMDA_RUN_ROOT HMDA_PARENT_RUN HMDA_SESSION_HOURS HMDA_WORKERS HMDA_BATCH_TOKENS
export MPLBACKEND=Agg
mkdir -p "$HMDA_RUN_ROOT/logs"
command -v pdftotext >/dev/null
nvidia-smi
[[ -x .venv/bin/python ]] || { echo 'Extract update into existing project folder with .venv.' >&2; exit 1; }
[[ -f "$HMDA_PARENT_RUN/manifest.json" ]] || { echo "Missing parent manifest: $HMDA_PARENT_RUN" >&2; exit 1; }
.venv/bin/python -u run_group70_fast.py 2>&1 | tee "$HMDA_RUN_ROOT/logs/fast_launch_$(date +%Y%m%d_%H%M%S).log"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${HMDA_RUN_ROOT:=$HOME/scratch/cse8803/hmda_group70_results}"
: "${HMDA_SESSION_HOURS:=7}"
export HMDA_RUN_ROOT HMDA_SESSION_HOURS
export MPLBACKEND=Agg
mkdir -p "$HMDA_RUN_ROOT/logs"
command -v pdftotext >/dev/null
nvidia-smi
if [[ ! -x .venv/bin/python ]]; then
  echo 'Existing .venv not found. Extract this update into your original project directory.' >&2
  exit 1
fi
.venv/bin/python -u run_group70.py 2>&1 | tee "$HMDA_RUN_ROOT/logs/launch_$(date +%Y%m%d_%H%M%S).log"

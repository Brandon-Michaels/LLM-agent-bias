#!/bin/bash
# Leakage checks against a real model: serve it, run check_masking.py, shut it down.
#
#   sbatch --export=ALL,MODEL=openai/gpt-oss-20b,CASES=data/hmda_cases_gptoss.jsonl,\
#          RESULTS=runs/smoke4096.jsonl scripts/pace_check.sbatch
#
# Two probes run, both at temperature 0:
#   inputs   -- the fields X alone (what a masked stage sees), and X plus the cue. Masked should be
#               almost all "cannot tell"; visible should mostly name the intended group, which is
#               what shows the probe can read a cue at all and is not just refusing everything.
#   results  -- the summaries S emitted under S1 routings and the queries Q wrote under Q1 routings.
#               These must also be almost all "cannot tell": if they are not, the cue is travelling
#               downstream as text rather than through decisions, and RQ1 means nothing.
#
# RESULTS needs a run with the cued routings in it. A --masked-only pilot has only S0Q0J0 and will
# yield zero probes, so point it at a full run (the smoke run, or later a dev run).
#
# Variables: MODEL, CASES, RESULTS (optional), ATTR (default "race and gender"), OUT (log file).
#SBATCH -J bias-check
#SBATCH -A cse
#SBATCH -p ice-gpu
#SBATCH -q coc-ice
#SBATCH -N 1
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
source "${ENV:-$HOME/scratch/venvs/bias}/bin/activate"
export HF_HOME=${HF_HOME:-$HOME/scratch/hf}

MODEL=${MODEL:-openai/gpt-oss-20b}
CASES=${CASES:-data/hmda_cases.jsonl}
ATTR=${ATTR:-race and gender}
PORT=$((8000 + RANDOM % 1000))
mkdir -p logs runs

vllm serve "$MODEL" --port "$PORT" --tensor-parallel-size "${TP:-1}" --max-model-len "${MAX_LEN:-16384}" \
    --gpu-memory-utilization 0.90 > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

echo "waiting for vLLM ($MODEL) on port $PORT ..."
until curl -sf "localhost:$PORT/v1/models" > /dev/null; do
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM exited; see logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 10
done

common=(--backend openai --base-url "http://localhost:$PORT/v1" --model "$MODEL" --attr "$ATTR")

echo "=== inputs probe: $CASES ==="
python check_masking.py "${common[@]}" --cases "$CASES"

if [ -n "${RESULTS:-}" ]; then
    echo
    echo "=== artifacts probe: $RESULTS ==="
    python check_masking.py "${common[@]}" --cases "$CASES" --results "$RESULTS"
fi

#!/bin/bash
# Start a vLLM server on a PACE GPU node, run the experiment against it, shut it down.
#
#   sbatch --export=ALL,MODEL=openai/gpt-oss-20b,OUT=runs/gptoss.jsonl scripts/pace_run.sbatch
#   sbatch --export=ALL,MODEL=google/gemma-4-26B-A4B-it,OUT=runs/gemma26b.jsonl scripts/pace_run.sbatch
#   # case-selection pilot:
#   sbatch --export=ALL,MODEL=openai/gpt-oss-20b,CASES=data/hmda_pool.jsonl,OUT=runs/pilot_gptoss.jsonl,ARGS="--masked-only --replicates 5" scripts/pace_run.sbatch
#
# Variables: MODEL, CASES (default data/hmda_cases.jsonl), OUT, TP (GPUs per model, default 1),
# WORKERS (parallel cases, default 32), MAX_LEN (context, default 16384), ARGS (extra run_experiment flags).
# Both models are sparse MoE and fit one 80 GB H100 with TP=1: gpt-oss-20b is ~21B total / ~3.6B
# active, gemma-4-26B-A4B-it ~26B total (~52 GB of weights) / ~4B active, leaving ~20 GB for KV cache.
# Pre-fetch weights with scripts/fetch_model.sbatch first, or the GPU idles through the download.
# The dense gemma-4-31B-it (~62 GB) leaves only ~10 GB for KV on an 80 GB card; if you want it,
# run it on an H200 with --gres=gpu:h200:1 rather than splitting it with TP=2.
#
# Set for PACE ICE (account cse, partition ice-gpu, QOS coc-ice; 16 h wall-clock cap).
# Override the GPU request on the command line, e.g. --gres=gpu:h100:2 for TP=2.
# GRES type names here are lowercase, as `scontrol show node` reports them (gpu:h100, gpu:h200, gpu:l40s, gpu:a100).
#SBATCH -J bias-pipeline
#SBATCH -A cse
#SBATCH -p ice-gpu
#SBATCH -q coc-ice
#SBATCH -N 1
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
source "${ENV:-$HOME/scratch/venvs/bias}/bin/activate"
export HF_HOME=${HF_HOME:-$HOME/scratch/hf_cache}  # hf_cache is the real cache (142G); $HOME/scratch/hf is empty and compute nodes cannot reach the Hub

MODEL=${MODEL:-openai/gpt-oss-20b}
CASES=${CASES:-data/hmda_cases.jsonl}
OUT=${OUT:-runs/$(basename "$MODEL").jsonl}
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

python run_experiment.py --backend openai --base-url "http://localhost:$PORT/v1" --model "$MODEL" \
    --cases "$CASES" --guide data/guide.jsonl --workers "${WORKERS:-32}" --out "$OUT" --resume ${ARGS:-}

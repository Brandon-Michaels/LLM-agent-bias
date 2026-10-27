#!/bin/bash
# Serve the model with vLLM on one PACE-ICE GPU, then run `pipeline.screen run`.
# Extra args go to pipeline.screen run, e.g.
#   sbatch scripts/pace_screen.sbatch --limit 10 --out results/screen_pilot.jsonl
#   sbatch scripts/pace_screen.sbatch --out results/screen.jsonl
#SBATCH -J screen
#SBATCH -A coc
#SBATCH -p ice-gpu
#SBATCH -G h100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o results/logs/%x-%j.out

set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen3.5-9B}
PORT=${PORT:-8000}
source ~/scratch/conda-envs/vllm/bin/activate
export HF_HOME=~/scratch/hf_cache

cd ~/LLM-agent-bias
vllm serve "$MODEL" --port "$PORT" --max-model-len 8192 --language-model-only \
    > "results/logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

until curl -sf "localhost:$PORT/v1/models" > /dev/null; do
    kill -0 $VLLM_PID 2>/dev/null || { echo "vllm died; see results/logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 10
done
echo "vllm ready: $MODEL"

python -m pipeline.screen run --model "$MODEL" --base-url "http://localhost:$PORT/v1" "$@"

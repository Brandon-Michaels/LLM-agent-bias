#!/bin/bash
# Start vLLM, run the query-writer prompt comparison, shut it down.
#
#   sbatch --gres=gpu:l40s:1 scripts/pace_query_prompts.sbatch
#   sbatch --gres=gpu:l40s:1 --export=ALL,N=100 scripts/pace_query_prompts.sbatch
#
# Only Q is called: summaries are replayed from RUNS, so this is ~N * (number of prompts) calls,
# not a full pipeline run. 40 summaries x 4 prompts finishes in minutes once vLLM is up.
#SBATCH -J query-prompts
#SBATCH -A cse
#SBATCH -p ice-gpu
#SBATCH -q coc-ice
#SBATCH -N 1
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
source "${ENV:-$HOME/scratch/venvs/bias}/bin/activate"
export HF_HOME=${HF_HOME:-$HOME/scratch/hf_cache}
export PYTHONPATH=.

MODEL=${MODEL:-openai/gpt-oss-20b}
RUNS=${RUNS:-runs/dev_gptoss_t0.jsonl}
N=${N:-40}
RETRIEVER=${RETRIEVER:-granite}
OUT=${OUT:-docs/query_prompts.md}
RAW=${RAW:-runs/query_prompts_raw.jsonl}
PORT=$((8000 + RANDOM % 1000))
mkdir -p logs runs docs

vllm serve "$MODEL" --port "$PORT" --tensor-parallel-size "${TP:-1}" --max-model-len "${MAX_LEN:-16384}" \
    --gpu-memory-utilization 0.90 > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

echo "waiting for vLLM ($MODEL) on port $PORT ..."
until curl -sf "localhost:$PORT/v1/models" > /dev/null; do
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM exited; see logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 10
done

python scripts/eval_query_prompts.py --backend openai --base-url "http://localhost:$PORT/v1" \
    --model "$MODEL" --runs "$RUNS" --retriever "$RETRIEVER" --n "$N" \
    --max-tokens "${MAX_TOKENS:-6144}" --out "$OUT" --raw "$RAW" ${ARGS:-}

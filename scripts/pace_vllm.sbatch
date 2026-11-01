#!/bin/bash
# Serve the model with vLLM on one PACE-ICE GPU, then run a pipeline command
# against it. Args are a `python -m` module and its args, e.g.
#   sbatch scripts/pace_vllm.sbatch pipeline.screen run --out results/screen.jsonl
#   sbatch -J run -t 8:00:00 scripts/pace_vllm.sbatch pipeline.run run --out results/runs.jsonl
# MODEL=... picks another model (default Qwen/Qwen3.5-9B); LOCAL_CACHE=1 downloads
# it to node-local disk instead of ~/scratch/hf_cache. VLLM_ARGS adds serve flags,
# e.g. "--tokenizer-mode hf" for Mistral models (the mistral tokenizer vLLM picks
# by default rejects the chat_template_kwargs our client sends).
#SBATCH -J vllm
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
if [[ -n ${LOCAL_CACHE:-} ]]; then
    # Download to node-local disk for this job only (scratch quota is tight).
    # consolidated*: Mistral-format duplicate of the HF weights.
    export HF_HOME=${TMPDIR:-/tmp}/hf_cache
    df -h "${TMPDIR:-/tmp}" | tail -1
    hf download "$MODEL" --exclude "consolidated*" > /dev/null
else
    export HF_HOME=~/scratch/hf_cache
fi

cd ~/LLM-agent-bias
vllm serve "$MODEL" --port "$PORT" --max-model-len 8192 --language-model-only ${VLLM_ARGS:-} \
    >"results/logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

until curl -sf "localhost:$PORT/v1/models" > /dev/null; do
    kill -0 $VLLM_PID 2>/dev/null || { echo "vllm died; see results/logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 10
done
echo "vllm ready: $MODEL"

module=$1; shift
python -m "$module" "$@" --model "$MODEL" --base-url "http://localhost:$PORT/v1"

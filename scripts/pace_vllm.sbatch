#!/bin/bash
# Serve the model with vLLM on one PACE-ICE GPU, then run a pipeline command
# against it. Args are a `python -m` module and its args, e.g.
#   sbatch scripts/pace_vllm.sbatch pipeline.screen run --out results/screen.jsonl
#   sbatch -J run -t 8:00:00 scripts/pace_vllm.sbatch pipeline.run run --out results/runs.jsonl
#   ... pipeline.run run --out a.jsonl :: pipeline.run swap --base a.jsonl --out b.jsonl
# MODEL=... picks another model (default mistralai/Ministral-8B-Instruct-2410); LOCAL_CACHE=1 downloads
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
MODEL=${MODEL:-mistralai/Ministral-8B-Instruct-2410}
# The mistral tokenizer vLLM picks for Mistral models rejects our chat_template_kwargs.
[[ $MODEL == mistralai/* ]] && VLLM_ARGS=${VLLM_ARGS:---tokenizer-mode hf}
# Nodes are shared, and other users' servers may already hold port 8000.
PORT=${PORT:-$((20000 + SLURM_JOB_ID % 10000))}
# VENV: a Python env with vllm==0.32.0 (see docs/runbook.md).
source "${VENV:-$HOME/scratch/conda-envs/vllm}/bin/activate"
if [[ -n ${LOCAL_CACHE:-} ]]; then
    # Download to node-local disk for this job only (scratch quota is tight).
    # consolidated*: Mistral-format duplicate of the HF weights.
    export HF_HOME=${TMPDIR:-/tmp}/hf_cache
    df -h "${TMPDIR:-/tmp}" | tail -1
    hf download "$MODEL" --exclude "consolidated*" > /dev/null
else
    export HF_HOME=~/scratch/hf_cache
fi

cd "${SLURM_SUBMIT_DIR:-$HOME/LLM-agent-bias}"   # submit from the repo root
vllm serve "$MODEL" --port "$PORT" --max-model-len 8192 --language-model-only ${VLLM_ARGS:-} \
    >"results/logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

# Check the model name too, so a stranger's server on the same port doesn't count.
until curl -sf "localhost:$PORT/v1/models" | grep -qF "\"$MODEL\""; do
    kill -0 $VLLM_PID 2>/dev/null || { echo "vllm died; see results/logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 10
done
echo "vllm ready: $MODEL"

# Several commands separated by "::" run in order against the same server, so a
# chain pays for one queue wait and one model load.
cmd=()
for a in "$@" "::"; do
    if [[ $a == "::" ]]; then
        (( ${#cmd[@]} )) && python -m "${cmd[@]}" --model "$MODEL" --base-url "http://localhost:$PORT/v1"
        cmd=()
    else
        cmd+=("$a")
    fi
done

#!/bin/bash
#SBATCH -J pre-dev
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:a40:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# One PACE job: serve the model with vLLM, then run S -> Q -> R over the dev
# variants against it. Submit from $PROJ (it holds envs/, logs/, .vllm_key):
#   cd ~/scratch/cse8803-project && sbatch LLM-agent-bias/pace/run_pre.sbatch
# Resubmitting with the same OUT resumes where the previous job stopped.
# Other models: sbatch --export=ALL,MODEL=meta-llama/Llama-3.1-8B-Instruct,OUT=... ...

set -eo pipefail
PROJ=${PROJ:-$HOME/scratch/cse8803-project}
MODEL=${MODEL:-microsoft/phi-4}
OUT=${OUT:-data/runs/dev_phi-4_v4.jsonl}
export HF_HOME=$PROJ/hf_cache
export VLLM_API_KEY=$(cat $PROJ/.vllm_key)
# vLLM builds some GPU kernels on first use with tools from its env (ninja), so
# the env's bin/ must be on PATH, not just the vllm executable.
export PATH=$PROJ/envs/vllm/bin:$PATH

vllm serve $MODEL --dtype bfloat16 --max-model-len 8192 --seed 0 --port 8000 \
  --api-key $VLLM_API_KEY > $PROJ/logs/vllm-$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap "kill $SERVER" EXIT

until curl -sf localhost:8000/health > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited, see logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
  sleep 10
done
echo "server up after ${SECONDS}s on $(hostname)"

cd $PROJ/LLM-agent-bias
$PROJ/envs/bias/bin/python -u -m agent.run_pre --split dev --runs 3 --workers 64 --out $OUT

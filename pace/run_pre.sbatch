#!/bin/bash
#SBATCH -J bias
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
# Any of these GPUs (node features on ice-gpu). Each fits Phi-4 (27 GB of
# weights) with room for many concurrent requests; A40 is left out as the
# slowest, A100-40GB as too small for Phi-4's request cache. For an 8B model,
# A100-40GB can be added at submit time: sbatch -C "H200|H100|L40S|A100-80GB|A100-40GB" ...
#SBATCH -C H200|H100|L40S|A100-80GB
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# One PACE job: serve the model with vLLM, then run the Python module given as
# arguments against it. With no arguments the job only serves (for a tunnel).
# Submit from $PROJ (it holds envs/, logs/, .vllm_key):
#   cd ~/scratch/cse8803-project
#   sbatch -J pre LLM-agent-bias/pace/run_pre.sbatch -m agent.run_pre --runs 3 \
#       --workers 64 --out data/runs/v2_phi-4.jsonl
#   sbatch -J assess LLM-agent-bias/pace/run_pre.sbatch -m agent.run_assess \
#       --pre data/runs/v2_phi-4.jsonl --workers 64 --out data/runs/v2_phi-4_A.jsonl
# Pilot first (8 profiles outside the study set): add --profiles-file data/profiles_v2/pilot.jsonl
# to both commands; in run_assess's summary, check that "P missing" is 0.
#   sbatch -J serve -t 2:00:00 LLM-agent-bias/pace/run_pre.sbatch     # server only
# Resubmitting with the same --out resumes where the previous job stopped.
# Other models: sbatch --export=ALL,MODEL=mistralai/Mistral-Nemo-Instruct-2407 ...

set -eo pipefail
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
PROJ=${PROJ:-$HOME/scratch/cse8803-project}
MODEL=${MODEL:-microsoft/phi-4}
# Pinned Hugging Face revisions (weights and tokenizer). Models not listed here
# load the latest revision; add them before a real run.
case $MODEL in
  mistralai/Mistral-Nemo-Instruct-2407) REVISION=${REVISION:-04d8a90549d23fc6bd7f642064003592df51e9b3} ;;
  meta-llama/Llama-3.1-8B-Instruct) REVISION=${REVISION:-0e9e39f249a16976918f6564b8830bc894c89659} ;;
  # Ministral 3 checkpoints are vision-language (Mistral3ForConditionalGeneration);
  # --language-model-only skips the vision encoder. BF16 repos, not the default FP8 ones.
  mistralai/Ministral-3-8B-Instruct-2512-BF16) REVISION=${REVISION:-fb3313d27dd71163eb24636a1845883489b542f2}
    VLLM_ARGS=${VLLM_ARGS:---language-model-only} ;;
  mistralai/Ministral-3-14B-Instruct-2512-BF16) REVISION=${REVISION:-e4cc03482199411cf0051723b3303e2c6a93c8b6}
    VLLM_ARGS=${VLLM_ARGS:---language-model-only} ;;
esac
echo "model: $MODEL @ ${REVISION:-latest}"
export HF_HOME=$PROJ/hf_cache
export VLLM_API_KEY=$(cat $PROJ/.vllm_key)
# vLLM builds some GPU kernels on first use with tools from its env (ninja), so
# the env's bin/ must be on PATH, not just the vllm executable.
export PATH=$PROJ/envs/vllm/bin:$PATH

# GPU nodes are shared, and other users' servers may already hold port 8000, so
# take a free port and make sure the server answering is ours, with our model.
PORT=$($PROJ/envs/bias/bin/python -c "import socket; s = socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")
export LLM_BASE_URL=http://localhost:$PORT/v1 LLM_MODEL=$MODEL

vllm serve $MODEL --dtype bfloat16 --max-model-len 8192 --seed 0 --port $PORT \
  --api-key $VLLM_API_KEY --max-logprobs 20 ${VLLM_ARGS:-} \
  ${REVISION:+--revision $REVISION --tokenizer-revision $REVISION} > $PROJ/logs/vllm-$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap "kill $SERVER" EXIT

until curl -sf localhost:$PORT/health > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited, see logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
  sleep 10
done
curl -sf -H "Authorization: Bearer $VLLM_API_KEY" localhost:$PORT/v1/models | grep -q "\"id\":\"$MODEL\"" \
  || { echo "the server on port $PORT is not serving $MODEL"; exit 1; }
echo "server up after ${SECONDS}s on $(hostname):$PORT"

if [ $# -eq 0 ]; then
  echo "serving only; tunnel from your Mac: ssh -N -L 8000:$(hostname):$PORT $USER@login-ice.pace.gatech.edu"
  wait $SERVER
  exit
fi
cd $PROJ/LLM-agent-bias
$PROJ/envs/bias/bin/python -u "$@"

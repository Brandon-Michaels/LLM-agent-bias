#!/bin/bash
#SBATCH -J shard
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C H200|H100|L40S|A100-80GB
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
# One shard of a run split across GPUs (submit with pace/submit_shards.sh, not by hand).
# Serves the model once, then for each profile in the shard list, one at a time:
#   run_pre -> run_assess -> slim copy -> mark done.
# Calls are shared only within a profile, so splitting by profile loses no sharing,
# and running one profile per invocation keeps the shared-call cache (in memory)
# to one profile. Resubmitting the same shard skips finished profiles and resumes
# the unfinished one where it stopped.
#
#   sbatch run_shard.sbatch <shard list file> <run dir>
# Environment (set by submit_shards.sh): PRE_ARGS, ASSESS_ARGS, PROFILES_FILE, KEEP_FULL,
# MODEL, REVISION, VLLM_ARGS (extra vllm serve flags), and the layout variables below.

set -eo pipefail
LIST=$1 RUN=$2
[ -f "$LIST" ] && [ -d "$RUN" ] || { echo "usage: sbatch run_shard.sbatch <shard list> <run dir>"; exit 2; }
PROJ=${PROJ:-$HOME/scratch/cse8803-project}
REPO=${REPO:-$PROJ/LLM-agent-bias}
PY=${PY:-$PROJ/envs/bias/bin/python}
VLLM_BIN=${VLLM_BIN:-$PROJ/envs/vllm/bin}
export HF_HOME=${HF_HOME:-$PROJ/hf_cache}
export VLLM_API_KEY=${VLLM_API_KEY:-$(cat $PROJ/.vllm_key 2>/dev/null || echo shard-$RANDOM$RANDOM)}
export PATH=$VLLM_BIN:$PATH
MODEL=${MODEL:-microsoft/phi-4}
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
PROFILES_FILE=${PROFILES_FILE:-data/profiles_v2/profiles.jsonl}
echo "shard $(basename $LIST): $(wc -l < $LIST) profiles  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "model: $MODEL @ ${REVISION:-latest}  code: $(git -C $REPO rev-parse --short HEAD)"

PORT=$($PY -c "import socket; s = socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")
export LLM_BASE_URL=http://localhost:$PORT/v1 LLM_MODEL=$MODEL
vllm serve $MODEL --dtype bfloat16 --max-model-len 8192 --seed 0 --port $PORT \
  --api-key $VLLM_API_KEY --max-logprobs 20 ${VLLM_ARGS:-} \
  ${REVISION:+--revision $REVISION --tokenizer-revision $REVISION} > $RUN/logs/vllm-$SLURM_JOB_ID.log 2>&1 &
SERVER=$!
trap "kill $SERVER 2>/dev/null" EXIT
until curl -sf localhost:$PORT/health > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited, see $RUN/logs/vllm-$SLURM_JOB_ID.log"; exit 1; }
  sleep 10
done
curl -sf -H "Authorization: Bearer $VLLM_API_KEY" localhost:$PORT/v1/models | grep -q "\"id\":\"$MODEL\"" \
  || { echo "the server on port $PORT is not serving $MODEL"; exit 1; }
echo "server up after ${SECONDS}s on $(hostname):$PORT"

cd $REPO
mkdir -p $RUN/pre $RUN/A $RUN/done
quiet() { grep --line-buffered -vE '^  [0-9]+/' || true; }
while read -r PID; do
  [ -z "$PID" ] && continue
  if [ -f $RUN/done/$PID ]; then echo "== $PID: done already"; continue; fi
  t0=$SECONDS
  echo "== $PID: run_pre"
  $PY -u -m agent.run_pre --profiles-file $PROFILES_FILE --profiles $PID $PRE_ARGS \
      --out $RUN/pre/$PID.jsonl 2>&1 | tee $RUN/logs/$PID.pre.log | quiet
  if grep -q "requests failed" $RUN/logs/$PID.pre.log; then echo "!! $PID: run_pre had failures; stopping"; exit 1; fi
  echo "== $PID: run_assess"
  $PY -u -m agent.run_assess --pre $RUN/pre/$PID.jsonl --profiles-file $PROFILES_FILE $ASSESS_ARGS \
      --out $RUN/A/$PID.jsonl 2>&1 | tee $RUN/logs/$PID.A.log | quiet
  if grep -q "requests failed" $RUN/logs/$PID.A.log; then echo "!! $PID: run_assess had failures; stopping"; exit 1; fi
  $PY -m analysis.slim $RUN/A/$PID.jsonl
  # Full A logs carry prompts and token logprobs (~20 KB a record); KEEP_FULL=0 deletes them once slimmed.
  case ${KEEP_FULL:-gzip} in
    0) rm $RUN/A/$PID.jsonl ;;
    gzip) gzip -f $RUN/A/$PID.jsonl ;;
  esac
  touch $RUN/done/$PID
  echo "== $PID: finished in $((SECONDS - t0))s"
done < $LIST
echo "shard complete"

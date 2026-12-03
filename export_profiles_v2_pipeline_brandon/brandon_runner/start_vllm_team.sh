#!/usr/bin/env bash
# Team-baseline server for Aaryan's pipeline (flags from LLM-agent-bias/pace/run_pre.sbatch: --dtype bfloat16 --max-model-len 8192 --seed 0 --max-logprobs 20).
# usage: MODEL=openai/gpt-oss-120b|openai/gpt-oss-20b PORT=8820 bash start_vllm_team.sh
MODEL=${MODEL:-openai/gpt-oss-20b}; PORT=${PORT:-8820}; MAXLEN=${MAXLEN:-8192}
case $MODEL in
  openai/gpt-oss-20b)  WEIGHTS=/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/cache/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee ;;
  openai/gpt-oss-120b) WEIGHTS=${W120:-/tmp/bm_hf/hub/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a} ;;
esac
export XDG_CACHE_HOME=/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/cache/xdg XDG_CONFIG_HOME=/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/cache/config VLLM_CACHE_ROOT=/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/cache/vllm VLLM_CONFIG_ROOT=/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/cache/vllm_config TRITON_CACHE_DIR=/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/cache/triton TORCHINDUCTOR_CACHE_DIR=/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/cache/torchinductor HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_API_KEY=$(cat /storage/ice1/4/8/bmichaels6/cse8803/team_run/.vllm_key)
[ "$MODEL" = openai/gpt-oss-120b ] && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # 2026-12-02: H100 80GB load OOM from fragmentation during MXFP4 swizzle
exec /storage/ice1/4/8/bmichaels6/cse8803/project/.venv/bin/python -m vllm.entrypoints.openai.api_server --model $WEIGHTS --served-model-name $MODEL \
  --host 127.0.0.1 --port $PORT --dtype bfloat16 --max-model-len $MAXLEN --seed 0 --max-logprobs 20 \
  --gpu-memory-utilization ${GPU_UTIL:-0.90} --max-num-seqs ${MAX_SEQS:-128} --max-num-batched-tokens ${MAX_BATCH:-16384} --enable-prefix-caching

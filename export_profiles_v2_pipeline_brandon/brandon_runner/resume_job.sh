#!/usr/bin/env bash
# One command per GPU allocation: start two vLLM servers for MODEL on this GPU, wait until both answer,
# then resume the block run (skips everything already saved). Run inside tmux on the compute node:
#
#   tmux new -s trun 'bash /storage/ice1/4/8/bmichaels6/cse8803/team_run/resume_job.sh'
#   MODEL=openai/gpt-oss-120b tmux new -s trun 'bash .../resume_job.sh'     (120B: one server, see below)
#
# Detach: Ctrl-b then d. The run stops launching new work 15 min before the Slurm job ends.
set -u
TR=/storage/ice1/4/8/bmichaels6/cse8803/team_run; cd $TR
MODEL=${MODEL:-openai/gpt-oss-20b}; TAG=${MODEL##*/}
if [ "$MODEL" = openai/gpt-oss-120b ]; then
  # 120B weights (65.6 GiB) are on node-local /tmp only when downloaded in this job; fetch if missing (free, ~1 min)
  W=/tmp/bm_hf/hub/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a
  [ -f $W/config.json ] || HF_HOME=/tmp/bm_hf /storage/ice1/4/8/bmichaels6/cse8803/project/.venv/bin/python -c \
    "from huggingface_hub import snapshot_download as s; s('openai/gpt-oss-120b', revision='b5c939de8f754692c1647ca79fbf85e8c1e70f8a', allow_patterns=['*.json','*.safetensors','*.jinja','tokenizer*','*.txt'], max_workers=16)"
  SERVERS="8820:0.88"
else
  SERVERS="8820:${GPU_UTIL_EACH:-0.38} 8821:${GPU_UTIL_EACH:-0.38}"   # 0.38 x2 leaves ~30 GB for the RB1 follow-up (MEMFRAC 0.22); use 0.44 when the GPU is not shared
fi
PORTS=""
for s in $SERVERS; do
  p=${s%%:*}; u=${s##*:}
  if ! curl -sf -H "Authorization: Bearer $(cat .vllm_key)" localhost:$p/v1/models | grep -q "\"$MODEL\""; then
    tmux new -d -s srv$p "MODEL=$MODEL PORT=$p GPU_UTIL=$u MAX_SEQS=512 MAX_BATCH=32768 bash start_vllm_team.sh 2>&1 | tee -a logs/vllm_${TAG}_$p.log"
    until curl -sf -H "Authorization: Bearer $(cat .vllm_key)" localhost:$p/v1/models 2>/dev/null | grep -q "\"$MODEL\""; do
      tmux has-session -t srv$p 2>/dev/null || { echo "server $p died; see logs/vllm_${TAG}_$p.log"; exit 1; }; sleep 10; done
  fi
  echo "server $p up"; PORTS=${PORTS:+$PORTS,}$p
done
MODEL=$MODEL PORTS=$PORTS LANES=${LANES:-4} WORKERS=${WORKERS:-192} bash run_blocks.sh

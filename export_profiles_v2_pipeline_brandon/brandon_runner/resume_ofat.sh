#!/usr/bin/env bash
# One-cue (OFAT) study, all 300 profiles: gpt-oss-20b first, then gpt-oss-120b. MULTI-JOB version (2026-11-30 night).
# One command per GPU job; several jobs may run it AT THE SAME TIME (watch_ofat.sh starts it on newly started jobs):
#   tmux new -s tofat 'bash /storage/ice1/4/8/bmichaels6/cse8803/team_run/resume_ofat.sh'
# - Chunks are claimed per job; a claim is taken over only when its job is no longer running (run_blocks_multi.sh).
# - Each job uses its own tmux socket and ports (two jobs can share a node), so its servers sit on its own GPU.
#   Main job keeps 8820/8821; others: PORT_A/PORT_B (watch_ofat.sh sets them from the job id).
# - Up to 3 passes per model; before each pass this job's claims on unsealed chunks are released (retry).
# - GPU: servers are sized from FREE memory; other processes are never touched.
#   20B: two servers. 120B: one server; H200 (>=130 GB): <=0.80, leaves ~50 GB (query encoders + one cs6999 worker);
#   H100 (80 GB): ~0.88, query encoders on CPU, 3 lanes.
set -u
TR=/storage/ice1/4/8/bmichaels6/cse8803/team_run; cd $TR
REPO=/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias
KEY=$(cat .vllm_key); J=${SLURM_JOB_ID:-nojob}; LOG=logs/resume_ofat.log
PA=${PORT_A:-8820}; PB=${PORT_B:-8821}
TM="tmux -L ofat$J"            # own tmux server per job: started inside this job, so it sees this job's GPU only
say(){ echo "[$(date '+%F %T')] [job $J] $*" | tee -a $LOG; }
done_chunks(){ ls $REPO/data/runs/v2_${1}_ofat/DONE_c* 2>/dev/null | wc -l; }
up(){ curl -sf -H "Authorization: Bearer $KEY" localhost:$1/v1/models 2>/dev/null | grep -q "\"$2\""; }
free_gb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }
total_gb(){ nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }
stop_server(){  # port model: only if that port really serves that model, and only sessions of this job's tmux server
  up $1 "$2" || return 0
  $TM kill-session -t srv$1 2>/dev/null; tmux kill-session -t srv$1 2>/dev/null
  for i in $(seq 60); do up $1 "$2" || break; sleep 2; done; sleep 10; }
start_server(){  # port model util
  $TM new -d -s srv$1 "MODEL=$2 PORT=$1 GPU_UTIL=$3 MAX_SEQS=512 MAX_BATCH=32768 bash start_vllm_team.sh 2>&1 | tee -a logs/vllm_${2##*/}_$1_j$J.log"
  until up $1 "$2"; do $TM has-session -t srv$1 2>/dev/null || { say "server $1 ($2) failed to start; see logs/vllm_${2##*/}_$1_j$J.log"; return 1; }; sleep 10; done
  say "server $1 up: $2 at gpu-memory-utilization $3"
}
release_mine(){  # this job's claims on unsealed chunks (no lanes of this job run between passes)
  local D=$REPO/data/runs/v2_${1}_ofat d oj n
  for d in $D/claims/c*; do
    [ -d "$d" ] || continue; read oj _ < $d/owner 2>/dev/null; n=$(printf %03d $((10#${d##*/c})))
    [ "$oj" = "$J" ] && [ ! -f $D/DONE_c$n ] && echo "released-by-$J 0" > $d/owner
  done
}
others_busy(){  # true if every unsealed chunk is claimed by another job that is still running
  local D=$REPO/data/runs/v2_${1}_ofat c n oj run; run=$(squeue -h -u $USER -t R -o %i 2>/dev/null) || return 0
  for c in $(seq 0 14); do n=$(printf %03d $c); [ -f $D/DONE_c$n ] && continue
    oj=""; read oj _ < $D/claims/c$n/owner 2>/dev/null
    [ -n "$oj" ] && [ "$oj" != "$J" ] && grep -qx "$oj" <<< "$run" && continue
    return 1
  done; return 0
}
run_model(){  # model-id tag lanes workers a_workers ports
  local M=$1 T=$2
  local pass=0
  while [ $pass -lt 3 ]; do
    [ $(done_chunks $T) -ge 15 ] && { say "$T: all 15 chunks done"; return 0; }
    pass=$((pass + 1))
    if [ $pass -gt 1 ] && others_busy $T; then   # the rest is held by other live jobs: wait (does not use up a pass)
      pass=$((pass - 1)); say "$T: remaining chunks are held by other running jobs; waiting 10 min"; sleep 600
      END=$(squeue -h -j $J -o %e 2>/dev/null)
      [ -n "$END" ] && [ $(( $(date -d "$END" +%s) - $(date +%s) )) -lt 1200 ] && { say "allocation nearly over"; exit 0; }
      continue
    fi
    say "$T: pass $pass ($(done_chunks $T)/15 chunks done)"; release_mine $T
    OFAT=1 OUT_SUFFIX=_ofat CHUNK=20 VPP=20 MODEL=$M PORTS=$6 LANES=$3 WORKERS=$4 A_WORKERS=$5 A_EVERY=90 bash run_blocks_multi.sh >> logs/trun_ofat_console_j$J.log 2>&1
    END=$(squeue -h -j $J -o %e 2>/dev/null)
    [ -n "$END" ] && [ $(( $(date -d "$END" +%s) - $(date +%s) )) -lt 1200 ] && { say "allocation nearly over; resume on the next one"; exit 0; }
  done
  [ $(done_chunks $T) -ge 15 ]
}

# ---------------- gpt-oss-20b
if [ $(done_chunks gpt-oss-20b) -lt 15 ]; then
  if ! up $PA openai/gpt-oss-20b || ! up $PB openai/gpt-oss-20b; then
    F=$(free_gb); TOT=$(total_gb); U=$(python3 -c "print(round(min(0.36, max(0.12, ($F - 26) / 2 / $TOT)), 2))")
    say "20B: free ${F}/${TOT} GB -> two servers at $U each"
    up $PA openai/gpt-oss-20b || start_server $PA openai/gpt-oss-20b $U || exit 1
    up $PB openai/gpt-oss-20b || start_server $PB openai/gpt-oss-20b $U || exit 1
  fi
  run_model openai/gpt-oss-20b gpt-oss-20b 4 128 48 $PA,$PB || { say "20B not complete after 3 passes; rerun this script"; exit 0; }
fi
stop_server $PA openai/gpt-oss-20b; stop_server $PB openai/gpt-oss-20b

# ---------------- gpt-oss-120b
W=/tmp/bm_hf/hub/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a
until [ -f $W/model.safetensors.index.json ] && [ $(ls $W/*.safetensors 2>/dev/null | wc -l) -ge 15 ]; do
  say "120B: weights not on node-local disk yet; downloading (free)"
  HF_HOME=/tmp/bm_hf /storage/ice1/4/8/bmichaels6/cse8803/project/.venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('openai/gpt-oss-120b', revision='b5c939de8f754692c1647ca79fbf85e8c1e70f8a', allow_patterns=['*.json','*.safetensors','*.jinja','tokenizer*','*.txt'], ignore_patterns=['original/*','metal/*'], max_workers=8)" >> logs/download_120b_j$J.log 2>&1 || sleep 60
done
TOT=$(total_gb); LANES120=4
if [ $TOT -lt 130 ]; then export RETRIEVER_DEVICE=cpu; LANES120=3; NEED=74; else NEED=100; fi
if ! up $PA openai/gpt-oss-120b; then
  while true; do
    F=$(free_gb); [ $F -ge $NEED ] && break
    say "120B: only ${F}/${TOT} GB free (needs >= $NEED); waiting for the GPU to free up"; sleep 300
  done
  if [ $TOT -lt 130 ]; then U=$(python3 -c "print(round(min(0.88, ($F - 7) / $TOT), 2))")
  else U=$(python3 -c "print(round(min(0.80, ($F - 50) / $TOT), 2))"); fi
  say "120B: free ${F}/${TOT} GB -> one server at $U (lanes $LANES120, encoder ${RETRIEVER_DEVICE:-cuda})"
  start_server $PA openai/gpt-oss-120b $U || exit 1
fi
run_model openai/gpt-oss-120b gpt-oss-120b $LANES120 96 32 $PA || { say "120B not complete after 3 passes; rerun this script"; exit 0; }
say "ONE-CUE STUDY COMPLETE for gpt-oss-20b and gpt-oss-120b"
stop_server $PA openai/gpt-oss-120b

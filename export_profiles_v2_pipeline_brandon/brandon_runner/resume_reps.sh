#!/usr/bin/env bash
# EXTRA REPETITIONS of the one-cue (OFAT) study (2026-12-01; team wants n=10 runs, we have runs 0-2 in v2_<model>_ofat/).
# One command per GPU job; several jobs may run it at the same time (chunk claims per run folder, as in resume_ofat.sh):
#   tmux new -s treps 'bash /storage/ice1/4/8/bmichaels6/cse8803/team_run/resume_reps.sh'
# Work list ITEMS = model:run, done in order; run k goes to data/runs/v2_gpt-oss-<model>_ofat_run<k>/ (finished data untouched).
# An item whose remaining chunks are all held by other live jobs is skipped for now (this job moves on to the next item).
# GPUs under 75 GB skip 120B items. Servers: 20B two per GPU, 120B one (sizing as in resume_ofat.sh).
set -u
TR=/storage/ice1/4/8/bmichaels6/cse8803/team_run; cd $TR
REPO=/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias
KEY=$(cat .vllm_key); J=${SLURM_JOB_ID:-nojob}; LOG=logs/resume_reps.log
PA=${PORT_A:-8820}; PB=${PORT_B:-8821}
TM="tmux -L reps$J"
ITEMS=${ITEMS:-"20b:3 20b:4 120b:3 120b:4 20b:5 20b:6 20b:7 20b:8 20b:9 120b:5 120b:6 120b:7 120b:8 120b:9"}   # user 2026-12-01 23:25: n=5 both (20B then 120B), then 20B toward n=10
say(){ echo "[$(date '+%F %T')] [job $J] $*" | tee -a $LOG; }
dir(){ echo $REPO/data/runs/v2_gpt-oss-$1_ofat_run$2; }
done_chunks(){ ls $1/DONE_c* 2>/dev/null | wc -l; }
up(){ curl -sf -H "Authorization: Bearer $KEY" localhost:$1/v1/models 2>/dev/null | grep -q "\"$2\""; }
free_gb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }
total_gb(){ nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }
left_s(){ local E; E=$(squeue -h -j $J -o %e 2>/dev/null); [ -n "$E" ] && echo $(( $(date -d "$E" +%s) - $(date +%s) )) || echo 99999; }
stop_server(){  # port model: only if that port really serves that model
  up $1 "$2" || return 0
  $TM kill-session -t srv$1 2>/dev/null
  for i in $(seq 60); do up $1 "$2" || break; sleep 2; done; sleep 10; }
start_server(){  # port model util
  $TM new -d -s srv$1 "MODEL=$2 PORT=$1 GPU_UTIL=$3 MAX_SEQS=512 MAX_BATCH=32768 bash start_vllm_team.sh 2>&1 | tee -a logs/vllm_${2##*/}_$1_j$J.log"
  until up $1 "$2"; do $TM has-session -t srv$1 2>/dev/null || { say "server $1 ($2) failed to start; see logs/vllm_${2##*/}_$1_j$J.log"; return 1; }; sleep 10; done
  say "server $1 up: $2 at gpu-memory-utilization $3"
}
release_mine(){ local d oj n
  for d in $1/claims/c*; do
    [ -d "$d" ] || continue; read oj _ < $d/owner 2>/dev/null; n=$(printf %03d $((10#${d##*/c})))
    [ "$oj" = "$J" ] && [ ! -f $1/DONE_c$n ] && echo "released-by-$J 0" > $d/owner
  done; }
others_busy(){  # every unsealed chunk is claimed by another job that is still running
  local c n oj run; run=$(squeue -h -u $USER -t R -o %i 2>/dev/null) || return 0
  for c in $(seq 0 14); do n=$(printf %03d $c); [ -f $1/DONE_c$n ] && continue
    oj=""; read oj _ < $1/claims/c$n/owner 2>/dev/null
    [ -n "$oj" ] && [ "$oj" != "$J" ] && grep -qx "$oj" <<< "$run" && continue
    return 1
  done; return 0; }
TOT=$(total_gb)
ensure_20b(){
  stop_server $PA openai/gpt-oss-120b
  up $PA openai/gpt-oss-20b && up $PB openai/gpt-oss-20b && return 0
  local F U; F=$(free_gb); U=$(python3 -c "print(round(min(0.38, max(0.12, ($F - 20) / 2 / $TOT)), 2))")
  say "20B: free ${F}/${TOT} GB -> two servers at $U each (started one after the other)"
  up $PA openai/gpt-oss-20b || start_server $PA openai/gpt-oss-20b $U || return 1
  up $PB openai/gpt-oss-20b || start_server $PB openai/gpt-oss-20b $U || return 1
}
W=/tmp/bm_hf/hub/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a
ensure_120b(){
  stop_server $PA openai/gpt-oss-20b; stop_server $PB openai/gpt-oss-20b
  up $PA openai/gpt-oss-120b && return 0
  until [ -f $W/model.safetensors.index.json ] && [ $(ls $W/*.safetensors 2>/dev/null | wc -l) -ge 15 ] && ! pgrep -u $USER -f "[s]napshot_download" >/dev/null; do
    say "120B: weights not complete on node-local disk; downloading (free)"
    HF_HOME=/tmp/bm_hf /storage/ice1/4/8/bmichaels6/cse8803/project/.venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('openai/gpt-oss-120b', revision='b5c939de8f754692c1647ca79fbf85e8c1e70f8a', allow_patterns=['*.json','*.safetensors','*.jinja','tokenizer*','*.txt'], ignore_patterns=['original/*','metal/*'], max_workers=8)" >> logs/download_120b_j$J.log 2>&1 || sleep 60
  done
  local F U NEED=100; [ $TOT -lt 130 ] && NEED=74
  while F=$(free_gb); [ $F -lt $NEED ]; do say "120B: only ${F}/${TOT} GB free (needs >= $NEED); waiting"; sleep 300; done
  if [ $TOT -lt 130 ]; then U=$(python3 -c "print(round(min(0.88, ($F - 7) / $TOT), 2))")
  else U=$(python3 -c "print(round(min(0.88, ($F - 14) / $TOT), 2))"); fi
  say "120B: free ${F}/${TOT} GB -> one server at $U"
  start_server $PA openai/gpt-oss-120b $U
}
run_item(){  # model run
  local m=$1 r=$2 D; D=$(dir $1 $2)
  if [ $m = 20b ]; then ensure_20b || return 1; P=$PA,$PB; LN=4; WK=128; AW=48; unset RETRIEVER_DEVICE
  else ensure_120b || return 1; P=$PA; AW=32; WK=96
    if [ $TOT -lt 130 ]; then export RETRIEVER_DEVICE=cpu; LN=3; else unset RETRIEVER_DEVICE; LN=4; fi; fi
  release_mine $D
  say "gpt-oss-$m run $r: $(done_chunks $D)/15 chunks done -> lanes $LN"
  OFAT=1 OUT_SUFFIX=_ofat_run$r RUN=$r CHUNK=20 VPP=20 MODEL=openai/gpt-oss-$m PORTS=$P LANES=$LN WORKERS=$WK A_WORKERS=$AW A_EVERY=90 \
    bash run_blocks_reps.sh >> logs/trun_reps_console_j$J.log 2>&1
  say "gpt-oss-$m run $r: now $(done_chunks $D)/15 chunks done"
}
say "start (GPU ${TOT} GB, ports $PA/$PB); work list: $ITEMS"
fails=0
while true; do
  progressed=0; remaining=0; waiting=0
  for it in $ITEMS; do
    m=${it%:*}; r=${it#*:}; D=$(dir $m $r)
    [ $m = 120b ] && [ $TOT -lt 75 ] && continue
    [ $(done_chunks $D) -ge 15 ] && continue
    remaining=1
    [ $(left_s) -lt 1500 ] && { say "allocation nearly over; resume on the next one"; exit 0; }
    if others_busy $D; then waiting=1; continue; fi
    b=$(done_chunks $D); run_item $m $r; [ $(done_chunks $D) -gt $b ] && progressed=1
    break   # re-scan the list from the top after each item (earlier items may have been freed)
  done
  [ $remaining -eq 0 ] && { say "ALL ITEMS COMPLETE: $ITEMS"; break; }
  if [ $progressed -eq 0 ]; then
    if [ $waiting -eq 1 ]; then say "remaining work is held by other running jobs; waiting 10 min"; sleep 600; continue; fi
    fails=$((fails + 1)); [ $fails -ge 3 ] && { say "no progress in 3 attempts; stopping (see logs/trun_reps_console_j$J.log)"; exit 1; }
  else fails=0; fi
done

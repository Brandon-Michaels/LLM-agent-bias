#!/usr/bin/env bash
# EXTRA-REPETITION variant (2026-12-01): RUN=k computes only run k (RUN_MIN=k, --runs k+1) into data/runs/v2_<model>_ofat_run<k>/.
# Copy of run_blocks_multi.sh (MULTI-JOB variant, 2026-11-30): claims are taken over only from jobs that are no longer running; per-job retrieval cache.
# Full v2 study run of Aaryan's pipeline (LLM-agent-bias: agent.run_pre + agent.run_assess, unchanged, via
# launch.py for the documented runtime settings), one model, parallel and resumable.
#
#   MODEL=openai/gpt-oss-20b PORT=8820 LANES=4 bash run_blocks.sh      (inside tmux; server must be up on PORT)
#
# Unit = chunk of 5 profiles (v2-000..004 = chunk 0; chunks 4b..4b+3 = 20-profile block b). LANES processes take
# chunks in order, so a block's 4 chunks run side by side and blocks complete one after another. In each lane,
# chunk c's assessor runs in the background while chunk c+1's S->Q->R runs.
# Resume: rerun the same command on any allocation. The repo scripts skip records already in their --out file;
# finished chunks (DONE marker) are skipped; claims from an older Slurm job are taken over.
set -u
RUN=${RUN:?set RUN=k (run index, 3..9)}
MODEL=${MODEL:-openai/gpt-oss-20b}; PORT=${PORT:-8820}; LANES=${LANES:-4}; WORKERS=${WORKERS:-192}
# VPP = variants per profile (844 factorial, 20 one-cue)
CHUNK=${CHUNK:-5}; VPP=${VPP:-844}; NCHUNK=$((300 / CHUNK)); FIRST=${FIRST:-0}; LAST=${LAST:-$((NCHUNK - 1))}
TAG=${MODEL##*/}
REPO=/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias
TR=/storage/ice1/4/8/bmichaels6/cse8803/team_run
PY=/storage/ice1/4/8/bmichaels6/cse8803/project/.venv/bin/python
OUT=data/runs/v2_$TAG${OUT_SUFFIX:-}; cd $REPO; mkdir -p $OUT/claims $OUT/cache $TR/logs
export LLM_BASE_URL=http://localhost:$PORT/v1 LLM_KEY_FILE=$TR/.vllm_key LLM_MODEL=$MODEL
export HF_HOME=/storage/ice1/4/8/bmichaels6/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
# rank-bm25 0.2.2 + snowballstemmer 3.1.1 (team pins), installed --no-deps so nothing shadows the venv
export PYTHONPATH=/storage/ice1/4/8/bmichaels6/cse8803/envs/pydeps_ret:${PYTHONPATH:-}
export LLM_MAX_TOKENS=${LLM_MAX_TOKENS:-2048} RETRIEVER_DEVICE=${RETRIEVER_DEVICE:-cuda}
JOB=${SLURM_JOB_ID:-nojob}
LOG=$TR/logs/run_blocks_$TAG${OUT_SUFFIX:-}.log
say(){ echo "[$(date '+%F %T')] $*" | tee -a $LOG; }

END=$(squeue -h -j $JOB -o %e 2>/dev/null); STOP=$(( $(date -d "${END:-2099-01-01}" +%s) - ${STOP_MARGIN:-900} ))
say "start $MODEL lanes=$LANES workers/process=$WORKERS max_tokens=$LLM_MAX_TOKENS retriever=$RETRIEVER_DEVICE job=$JOB ends=${END:-?} stop-launch=$(date -d @$STOP +%T)"
PORTS=${PORTS:-$PORT}; IFS=, read -ra PORTLIST <<< "$PORTS"   # several servers on one GPU: lanes spread over them
for p in "${PORTLIST[@]}"; do
  curl -sf -H "Authorization: Bearer $(cat $TR/.vllm_key)" localhost:$p/v1/models | grep -q "\"$MODEL\"" \
    || { say "server on $p is not serving $MODEL"; exit 1; }
done
cat > $OUT/RUN_SETTINGS.txt <<EOF
model=$MODEL design=${OFAT:+one-cue-at-a-time (OFAT=1, 20 variants/profile)} repo_head=$(git rev-parse HEAD) repo_dirty_files=$(git status --porcelain | grep -v '^??' | wc -l)
LLM_MAX_TOKENS=$LLM_MAX_TOKENS RETRIEVER_DEVICE=$RETRIEVER_DEVICE run=$RUN only (repetition $((RUN + 1)); runs 0-2 are in v2_${TAG}_ofat) conditions=none,S,Q,SQ (+A unexposed/exposed)
EOF

ids(){ seq -f "v2-%03g" $(($1 * CHUNK)) $(($1 * CHUNK + CHUNK - 1)) | paste -sd,; }
count(){ [ -f "$1" ] && wc -l < "$1" || echo 0; }
claim(){  # mkdir is atomic; a claim from another (dead) Slurm job is taken over
  local d=$OUT/claims/c$1
  if mkdir $d 2>/dev/null; then echo "$JOB $2" > $d/owner; return 0; fi
  read oj ol < $d/owner 2>/dev/null || return 1
  # several jobs may run at once (watch_ofat.sh): take over only if the owner job is no longer RUNNING (squeue failure = alive)
  if [ "$oj" != "$JOB" ]; then
    local run; run=$(squeue -h -u $USER -t R -o %i 2>/dev/null) || return 1
    grep -qx "$oj" <<< "$run" && return 1
    echo "$JOB $2" > $d/owner; return 0
  fi
  return 1
}
finalize(){
  local c=$1 C=$(printf %03d $1) pre=$OUT/pre_c$(printf %03d $1).jsonl A=$OUT/A_c$(printf %03d $1).jsonl
  $PY - "$pre" "$A" $((CHUNK * VPP * 4)) <<'EOF' || { say "chunk $C not complete yet"; return 1; }
import json, sys
pre, A, exp = sys.argv[1], sys.argv[2], int(sys.argv[3])
recs = [json.loads(l) for l in open(pre) if l.strip().endswith('}')]
keys = {(r['variant_id'], r['condition'], r['run']) for r in recs}
ok = sum(1 for r in recs if not r.get('error'))
a = {(json.loads(l)['variant_id'], json.loads(l)['condition'], json.loads(l)['run']) for l in open(A) if l.strip().endswith('}')}
assert len(keys) == exp, f'pre {len(keys)}/{exp}'
assert len(a) == 2 * ok, f'A {len(a)}/{2 * ok}'
EOF
  $PY -m analysis.slim $A >> $TR/logs/slim_$TAG${OUT_SUFFIX:-}.log 2>&1 && gzip -f $A && gzip -f $pre && touch $OUT/DONE_c$C \
    && say "chunk $C DONE (block $((c / 4)))"
}

lane(){
  local L=$1 APID="" c C
  export LLM_BASE_URL=http://localhost:${PORTLIST[$(( (L - 1) % ${#PORTLIST[@]} ))]}/v1
  say "lane $L -> $LLM_BASE_URL"
  for c in $(seq $FIRST $LAST); do
    C=$(printf %03d $c)
    [ -f $OUT/DONE_c$C ] && continue
    [ $(date +%s) -ge $STOP ] && { say "lane $L: deadline, stopping"; break; }
    claim $c $L || continue
    say "lane $L: chunk $C (profiles $(ids $c | cut -d, -f1)..) S->Q->R with the assessor following behind"
    RUN_MIN=$RUN RETRIEVAL_CACHE=$OUT/cache/retrieval_j${JOB}_lane$L.jsonl $PY -u $TR/launch.py agent.run_pre --profiles $(ids $c) --runs $((RUN + 1)) \
        --workers $WORKERS --out $OUT/pre_c$C.jsonl >> $TR/logs/pre_${TAG}${OUT_SUFFIX:-}_c$C.log 2>&1 &
    PPID_PRE=$!
    # Assessor follows behind: each pass assesses every finished S->Q->R record not yet assessed (run_assess skips
    # done keys and a truncated last line), so whole profiles become complete (all 8 conditions) progressively.
    while kill -0 $PPID_PRE 2>/dev/null; do
      sleep ${A_EVERY:-120}
      [ -s $OUT/pre_c$C.jsonl ] && $PY -u $TR/launch.py agent.run_assess --pre $OUT/pre_c$C.jsonl --profiles $(ids $c) \
          --workers ${A_WORKERS:-$WORKERS} --out $OUT/A_c$C.jsonl >> $TR/logs/A_${TAG}${OUT_SUFFIX:-}_c$C.log 2>&1
    done
    wait $PPID_PRE; say "lane $L: chunk $C run_pre exit $? ($(count $OUT/pre_c$C.jsonl) records)"
    [ $(date +%s) -ge $STOP ] && { say "lane $L: deadline; remaining assessor work of chunk $C left for next job"; break; }
    $PY -u $TR/launch.py agent.run_assess --pre $OUT/pre_c$C.jsonl --profiles $(ids $c) --workers ${A_WORKERS:-$WORKERS} \
        --out $OUT/A_c$C.jsonl >> $TR/logs/A_${TAG}${OUT_SUFFIX:-}_c$C.log 2>&1
    say "lane $L: chunk $C run_assess exit $? ($(count $OUT/A_c$C.jsonl) records)"; finalize $c
  done
  # (a chunk interrupted in an earlier job is re-claimed above: run_pre skips its saved records, run_assess resumes)
  say "lane $L finished"
}
for L in $(seq 1 $LANES); do lane $L & sleep 20; done
wait
say "all lanes finished for this allocation"

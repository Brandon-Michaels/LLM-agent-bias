#!/bin/bash
# Split a run across N GPU jobs by profile, and merge the results when they finish.
#
#   pace/submit_shards.sh <N> <run dir> [run_pre args...]      submit (or resubmit) N shards
#   pace/submit_shards.sh merge <run dir>                      check completeness, write A.slim.jsonl
#
# Examples (from the repo root):
#   pace/submit_shards.sh 16 ~/scratch/runs/v2_phi-4 --runs 10 --workers 64
#   pace/submit_shards.sh merge ~/scratch/runs/v2_phi-4
#   python -m analysis.additivity ~/scratch/runs/v2_phi-4/A.slim.jsonl
# Single-cue run (one demographic row per variant): pass --single-cue to run_pre, in its own
# run dir; run_assess and the analysis detect it from the variant IDs.
#   pace/submit_shards.sh 16 ~/scratch/runs/v2_phi-4_single --single-cue --runs 10 --workers 64
# Mitigations (agent.run_pre / run_assess flags; each needs its own run dir):
#   ASSESS_ARGS="--workers 64 --fair" pace/submit_shards.sh 16 ~/scratch/runs/v2_phi-4_fair \
#       --runs 10 --workers 64 --fair-stages S,Q                 # fairness instruction in S, Q, A
#   pace/submit_shards.sh 16 ~/scratch/runs/v2_phi-4_filter --runs 10 --workers 64 --filter-queries
#   python -m analysis.mitigation ~/scratch/runs/v2_phi-4/A.slim.jsonl ~/scratch/runs/v2_phi-4_fair/A.slim.jsonl
#
# Profiles are dealt round-robin over the sorted IDs, so every shard gets a similar mix
# of zones. Resubmitting the same command (e.g. after a time-out) skips finished profiles
# and resumes unfinished ones; the shard lists are kept from the first submit, so N and
# the run_pre args must not change for a run dir (they are checked).
#
# Environment: MODEL (default microsoft/phi-4), PROFILES_FILE (default data/profiles_v2/profiles.jsonl),
# ASSESS_ARGS (extra run_assess args, default "--workers 64"), KEEP_FULL (gzip | 1 | 0, default gzip),
# SBATCH_ARGS (extra sbatch args, e.g. "-t 4:00:00 -A cse -q coc-ice"), and PROJ, REPO, PY, VLLM_BIN,
# HF_HOME for a layout other than $HOME/scratch/cse8803-project (see run_shard.sbatch).
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(dirname "$HERE")}
PROJ=${PROJ:-$HOME/scratch/cse8803-project}
PY=${PY:-$PROJ/envs/bias/bin/python}
PROFILES_FILE=${PROFILES_FILE:-data/profiles_v2/profiles.jsonl}

if [ "$1" = merge ]; then
  RUN=$(realpath "$2")
  total=$(cat $RUN/shards/*.txt | wc -l); done_n=$(ls $RUN/done | wc -l)
  echo "$done_n of $total profiles done"
  if [ "$done_n" -lt "$total" ]; then
    echo "not done:"; cat $RUN/shards/*.txt | while read -r p; do [ -f $RUN/done/$p ] || echo "  $p"; done
    exit 1
  fi
  cat $RUN/A/*.slim.jsonl > $RUN/A.slim.jsonl
  echo "$(wc -l < $RUN/A.slim.jsonl) records -> $RUN/A.slim.jsonl"
  exit
fi

N=$1 RUN=$2; shift 2 || { echo "usage: $0 <N> <run dir> [run_pre args...]"; exit 2; }
PRE_ARGS="$*"
ASSESS_ARGS=${ASSESS_ARGS:---workers 64}
export REPO PROJ PY PROFILES_FILE PRE_ARGS ASSESS_ARGS   # passed to the jobs by --export=ALL
mkdir -p "$RUN"/{shards,logs,done}
RUN=$(realpath "$RUN")
CONFIG="N=$N MODEL=${MODEL:-microsoft/phi-4} PROFILES_FILE=$PROFILES_FILE PRE_ARGS=$PRE_ARGS ASSESS_ARGS=$ASSESS_ARGS"
if [ -f $RUN/config ]; then
  [ "$(cat $RUN/config)" = "$CONFIG" ] || { echo "$RUN was started with:"; cat $RUN/config; echo "not:"; echo "$CONFIG"; exit 1; }
else
  echo "$CONFIG" > $RUN/config
  (cd $REPO && $PY -c "
import json, sys
ids = sorted(json.loads(l)['profile_id'] for l in open('$PROFILES_FILE') if l.strip())
n = $N
for i in range(n):
    open(f'$RUN/shards/s{i:02d}.txt', 'w').write(''.join(p + '\n' for p in ids[i::n]))
print(f'{len(ids)} profiles -> {n} shards of {len(ids) // n}-{-(-len(ids) // n)}')
")
fi

for LIST in $RUN/shards/s*.txt; do
  S=$(basename $LIST .txt)
  if ! cat $LIST | while read -r p; do [ -f $RUN/done/$p ] || exit 1; done; then
    if squeue -h -u $USER -n "shard-$S" -o %i | grep -q .; then echo "$S: already queued or running"; continue; fi
    sbatch -J "shard-$S" -o "$RUN/logs/%x-%j.out" --export=ALL $SBATCH_ARGS $HERE/run_shard.sbatch $LIST $RUN
  else
    echo "$S: all profiles done"
  fi
done
echo "watch: squeue -u $USER;  then: $0 merge $RUN"

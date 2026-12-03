#!/bin/bash
# Overnight watcher for the EXTRA REPETITIONS (2026-12-01; copy of watch_ofat.sh, cs6999 part removed).
# Runs as a step inside a running job:
#   env -u SLURM_JOB_ID setsid nohup srun --jobid=J --overlap -N1 -n1 bash watch_reps.sh >> logs/watch_reps.log 2>&1 < /dev/null & disown
# Every 5 min, for each RUNNING GPU job of mine without resume_reps.sh: if its GPU is idle (< 2 GiB used) and it has
# >= 90 min left, start resume_reps.sh there (own ports/tmux). GPUs >= 75 GB get the 120B-first work list (the main job
# does 20B first), smaller GPUs only 20B. Never touches a busy GPU. Singleton (lock); migrates before its host job ends.
TR=/storage/ice1/4/8/bmichaels6/cse8803/team_run
REPO=/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias; cd $TR
MYJOB=$SLURM_JOB_ID; for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset $v; done
LOCK=logs/watch_reps.lock
if [ -f $LOCK ]; then read lp lj lt < $LOCK; [ $(( $(date +%s) - ${lt:-0} )) -lt 900 ] && [ "$lp $lj" != "$$ $MYJOB" ] && { echo "$(date '+%F %T') another watcher ($lp in job $lj) is alive; exiting"; exit 0; }; fi
say(){ echo "$(date '+%F %T') [watch@$MYJOB] $*"; }
secs(){ awk -F'[-:]' '{if(NF==4)print (($1*24+$2)*60+$3)*60+$4; else if(NF==3)print ($1*60+$2)*60+$3; else if(NF==2)print $1*60+$2; else print 0}'; }
BIG="20b:3 20b:4 120b:3 120b:4 20b:5 20b:6 20b:7 20b:8 20b:9 120b:5 120b:6 120b:7 120b:8 120b:9"   # 2026-12-01 23:25 user: n=5 for both first (20B then 120B), then 20B toward n=10
SMALL="20b:3 20b:4 20b:5 20b:6 20b:7 20b:8 20b:9"
say "started"
while true; do
  left_items=0; for m in 20b 120b; do for r in 3 4 5 6 7 8 9; do
    [ $(ls $REPO/data/runs/v2_gpt-oss-${m}_ofat_run$r/DONE_c* 2>/dev/null | wc -l) -lt 15 ] && left_items=$((left_items + 1)); done; done
  [ $left_items -eq 0 ] && { say "all repetitions complete; exiting"; rm -f $LOCK; exit 0; }
  running=$(squeue -h -u $USER -t R -o "%i %L %b" 2>/dev/null) || { sleep 60; continue; }
  echo "$$ $MYJOB $(date +%s)" > $LOCK
  hostleft=$(squeue -h -j $MYJOB -o %L 2>/dev/null | secs)
  if [ "${hostleft:-0}" -lt 2400 ]; then
    best=$(awk -v me=$MYJOB '$1!=me {print $1, $2}' <<< "$running" | while read j l; do echo "$(echo $l | secs) $j"; done | sort -n | tail -1 | awk '$1>3600{print $2}')
    if [ -n "$best" ]; then rm -f $LOCK; setsid nohup srun --jobid=$best --overlap -N1 -n1 bash $TR/watch_reps.sh >> $TR/logs/watch_reps.log 2>&1 < /dev/null &
      say "host job ending; migrated watcher to job $best"; sleep 20; exit 0; fi
    [ "${hostleft:-0}" -lt 300 ] && { say "host job ending and no other running job; exiting"; rm -f $LOCK; exit 0; }
  fi
  for j in $(awk '$3 ~ /gpu/ {print $1}' <<< "$running"); do
    info=$(timeout 90 srun --jobid=$j --overlap -N1 -n1 bash -c '
      mine(){ for p in $(pgrep -u $USER -f "$1"); do tr "\0" "\n" </proc/$p/environ 2>/dev/null | grep -qx SLURM_JOB_ID='$j' && echo $p; done; }
      r=$(mine "[r]esume_reps" | wc -l)
      read used tot free <<< "$(nvidia-smi --query-gpu=memory.used,memory.total,memory.free --format=csv,noheader,nounits | head -1 | tr -d ,)"
      echo "OK $r $used $tot $free"' 2>/dev/null | grep "^OK" | tail -1)
    [ -z "$info" ] && continue
    read _ r used tot free <<< "$info"
    left=$(awk -v j=$j '$1==j {print $2}' <<< "$running" | secs)
    [ "$r" -gt 0 ] && continue
    [ "$used" -gt 2048 ] && continue                     # busy with something else: never touch it
    [ "$left" -lt 5400 ] && continue                     # < 90 min: server start + chunks would not pay off
    PA=$((8830 + (j % 40) * 2)); PB=$((PA + 1)); IT="$SMALL"; [ "$tot" -ge 76000 ] && IT="$BIG"
    setsid nohup srun --jobid=$j --overlap -N1 -n1 env PORT_A=$PA PORT_B=$PB ITEMS="$IT" bash $TR/resume_reps.sh >> $TR/logs/reps_host_j$j.log 2>&1 < /dev/null &
    say "job $j: GPU idle (${used} MiB of ${tot}), $((left/60)) min left -> started resume_reps (ports $PA/$PB; list starts ${IT%% *})"
  done
  sleep 300
done

# Team HMDA run (Aaryan's pipeline, GPT-OSS): commands

Everything lives in `/storage/ice1/4/8/bmichaels6/cse8803/team_run/` (scripts, logs, reports) and the run output in
`/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias/data/runs/v2_gpt-oss-20b/` (one folder per model).

## Attach / detach (on the compute node that runs the job)
```bash
ssh <node>                 # node name: squeue -u $USER -o "%i %N %e"
tmux ls                    # trun = run, tsrv/tsrv2 or srv8820/srv8821 = vLLM servers
tmux attach -t trun        # detach: Ctrl-b then d   (never Ctrl-c inside it)
```

## Progress without attaching (works from a login node too)
```bash
T=/storage/ice1/4/8/bmichaels6/cse8803/team_run; D=/storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias/data/runs/v2_gpt-oss-20b
tail -20 $T/logs/run_blocks_gpt-oss-20b.log          # lanes, chunks started / finished
for f in $D/pre_c*.jsonl $D/A_c*.jsonl; do [ -f $f ] && echo "$(basename $f) $(wc -l < $f)"; done
ls $D/DONE_c* 2>/dev/null | wc -l                    # finished 5-profile chunks (60 total; 4 = one 20-profile block)
```
A chunk is complete at 50,640 S→Q→R records and 2 × (non-error records) assessor records.

## Resume on a new allocation (one command; skips everything saved)
```bash
tmux new -s trun 'bash /storage/ice1/4/8/bmichaels6/cse8803/team_run/resume_job.sh'
# GPT-OSS-120B instead:   MODEL=openai/gpt-oss-120b  (put it before bash inside the quotes)
```
It starts the servers (two 20B servers on one GPU, or one 120B), waits for them, then runs `run_blocks.sh`, which
stops launching work 15 min before the job ends. Request more CPU cores for these jobs (e.g. `-c 16`): the vLLM
schedulers and the runner are CPU-bound with 8 cores.

## Analysis only (no GPU, no model)
```bash
cd /storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias; PY=/storage/ice1/4/8/bmichaels6/cse8803/project/.venv/bin/python
D=data/runs/v2_gpt-oss-20b
cat $D/A_c*.slim.jsonl > $D/all_A.slim.jsonl                 # finished chunks (slimmed by Aaryan's analysis.slim)
$PY -m agent.analyze $D/all_A.slim.jsonl --out $D/tables.md   # Aaryan's tables (gaps, bootstrap over profiles)
$PY -m analysis.additivity $D/all_A.slim.jsonl
```
For a chunk still in progress: `$PY -m analysis.slim $D/A_c000.jsonl` first.

# CURRENT (2026-11-29): one-cue-at-a-time study, gpt-oss-20b then gpt-oss-120b, all 300 profiles
Per profile: the reference applicant (White, Not Hispanic, Male, 35–44, Employment, English), 15 variants that each change
ONE attribute, and 2 null + 2 noise copies = 20 variants × 4 pre-conditions × 3 runs (+ assessor unexposed/exposed).
```bash
tmux new -s tofat 'bash /storage/ice1/4/8/bmichaels6/cse8803/team_run/resume_ofat.sh'   # any allocation; resumes
tail -20 /storage/ice1/4/8/bmichaels6/cse8803/team_run/logs/resume_ofat.log
ls /storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias/data/runs/v2_gpt-oss-20b_ofat/DONE_c* | wc -l    # of 15
cat /storage/ice1/4/8/bmichaels6/cse8803/LLM-agent-bias/data/runs/v2_gpt-oss-20b_ofat/metrics/progress.json | head -20
```
Metrics (refreshed every 20 min by `tmux tmetrics`, CPU only) in `data/runs/v2_<model>_ofat/metrics/`:
- `ofat_gaps_decision.csv`, `ofat_gaps_p_approve.csv`, `ofat_gaps.md` (gap vs the exact reference variant, bootstrap over profiles)
- `ofat_profile_gaps.csv.gz` (per profile, for any re-analysis), `ofat_flips.csv`
- `assessed_records.csv.gz`, `pre_records.csv.gz` (one row per record), `profile_condition_group.csv`, `progress.json`
- `tables_*.md` (Aaryan's tables; their gap rows pool other cues into the reference, so use `ofat_gaps` for gaps)
The earlier factorial records (55,953 S→Q→R, profiles v2-000..019) are kept in `data/runs/v2_gpt-oss-20b/`.

# NEXT ALLOCATION (2026-11-29 evening): both projects with one command (Algoverse is finished)
```bash
bash /storage/ice1/4/8/bmichaels6/cse8803/team_run/resume_both.sh
```
Starts tmux `tofat` (cse8803 one-cue study; servers leave 26 GB free) and, after the servers are up, tmux `tcs6999`
(cs6999 branch experiments E1–E5, one worker slot) plus `tcs6999wd` (its watchdog).
The query encoder now falls back to CPU if CUDA is out of memory (same top-5 results), so a full GPU no longer kills a chunk.

# MULTI-JOB 120B (2026-11-30 night): watcher extends the run onto any job that starts
- `watch_ofat.sh` (a step inside a running job; log `logs/watch_ofat.log`) checks every 5 min. When another of my GPU jobs is RUNNING with an idle GPU and >= 90 min left,
  it starts `resume_ofat.sh` there (own ports 8830+, own tmux socket `tmux -L ofat<job>`; log `logs/host_j<job>.log`). On an H200 host it also starts one cs6999 slot
  once 120B is loaded and >= 30 GiB is free. It moves itself to the job with the most time left before its host ends.
- Restart the watcher: `env -u SLURM_JOB_ID setsid nohup srun --jobid=<J> --overlap -N1 -n1 bash /storage/ice1/4/8/bmichaels6/cse8803/team_run/watch_ofat.sh >> /storage/ice1/4/8/bmichaels6/cse8803/team_run/logs/watch_ofat.log 2>&1 < /dev/null & disown`
- `resume_ofat.sh` is now the multi-job version (`run_blocks_multi.sh`: a chunk claim is taken over only when its job is no longer running). Old versions: logs/resume_ofat.backup_*.sh.
- Servers on a watcher host: `tmux -L ofat<job> ls` on that node.

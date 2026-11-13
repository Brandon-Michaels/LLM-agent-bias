#!/usr/bin/env bash
# Starts a private vLLM server, runs the phases in $PHASES (default: guard then band), stops the server.
#   guard = leak_guard.py   (query-stage leakage test, ~3,400 short calls, ~15-25 min)
#   band  = band_experiment.py (326 apps x 20 cues assessor-only, ~2.5-3 h)
# Interactive (shared GPU):  GPU_UTIL=0.40 bash run_band.sh        (needs ~35 GB free VRAM)
# Batch (own GPU):           sbatch run_band.sbatch                 (uses GPU_UTIL=0.88)
set -euo pipefail
B=/storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/band_runs
cd "$B"
: "${GPU_UTIL:=0.40}" "${BAND_HOURS:=3.0}" "${PHASES:=guard band}" "${BAND_WORKERS:=40}" "${BAND_REPEATS:=2}" "${BAND_N_NEW:=256}"
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
need=$(python3 -c "print(int($total*$GPU_UTIL)+2000)")
if (( free < need )); then echo "Only ${free} MiB free; need ~${need} MiB for GPU_UTIL=$GPU_UTIL. Not starting (protects other jobs)." >&2; exit 2; fi
sed -i "s/--gpu-memory-utilization [0-9.]*/--gpu-memory-utilization $GPU_UTIL/" start_vllm.sh
./start_vllm.sh > vllm.log 2>&1 & SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  curl -s -m 3 -H "Authorization: Bearer bandlocal" http://127.0.0.1:8813/v1/models >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited; see $B/vllm.log" >&2; exit 1; }
  sleep 10
done
export BAND_HOURS BAND_WORKERS BAND_REPEATS BAND_N_NEW GUARD_WORKERS="$BAND_WORKERS"
PY=/storage/ice1/4/8/bmichaels6/cse8803/project/.venv/bin/python
for ph in $PHASES; do
  case $ph in
    guard) $PY -u leak_guard.py 2>&1 | tee -a guard_run.log ;;
    band)  $PY -u band_experiment.py 2>&1 | tee -a band_run.log ;;
  esac
done

#!/bin/bash
# Run the repo's analyses on merged runs (A.slim.jsonl from pace/submit_shards.sh merge), one at a
# time and single-threaded, then export the CSVs for the results report (analysis.export_csv).
# Run from the repo root, on a compute node (not a login node).
#
#   analysis/run_analysis.sh <out dir> <run name>=<run dir>[:<mitigation label>] ...
#
# analysis.mitigation compares every pair of runs, earlier vs later in the order given (so list the
# unmitigated run first). Set MODEL, DESIGN, BASELINE for the CSV columns.
#
# The Llama-3.1-8B report (docs/results/llama31-8b_one_at_a_time_data/) corresponds to the command
# below. Its analyses ran with these same commands, and export_csv reproduces its CSVs byte for byte:
#   MODEL=meta-llama/Llama-3.1-8B-Instruct DESIGN=one_at_a_time BASELINE=reference_applicant \
#   analysis/run_analysis.sh /coc/flash7/seom35/analysis/final \
#       base=/coc/flash7/seom35/runs/v2_llama31-8b_base:none \
#       fair=/coc/flash7/seom35/runs/v2_llama31-8b_fair:fair_SQA \
#       fair_filter=/coc/flash7/seom35/runs/v2_llama31-8b_fair_filter:fair_SQA+query_filter
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
: "${MODEL:?set MODEL}" "${DESIGN:?set DESIGN (one_at_a_time|single_cue|combined_cue)}" \
  "${BASELINE:?set BASELINE (reference_applicant|no_cue)}"
O=$1; shift; mkdir -p "$O"
NAMES=() LABELS=()
for spec in "$@"; do
  name=${spec%%=*} rest=${spec#*=}
  dir=${rest%%:*} label=none; [[ $rest == *:* ]] && label=${rest#*:}
  ln -sf "$(realpath "$dir")/A.slim.jsonl" "$O/$name.slim.jsonl"
  NAMES+=("$name") LABELS+=("$name=$label")
done
for r in "${NAMES[@]}"; do
  echo "== analyze $r"; $PY -m agent.analyze "$O/$r.slim.jsonl" --out "$O/tables_$r.md" > "$O/analyze_$r.log" 2>&1
  echo "== additivity $r"; $PY -m analysis.additivity "$O/$r.slim.jsonl" > "$O/additivity_$r.txt" 2>&1
done
C=none,S,Q,SQ,A,SA,QA,SQA
for ((i = 0; i < ${#NAMES[@]}; i++)); do
  for ((j = i + 1; j < ${#NAMES[@]}; j++)); do
    a=${NAMES[i]} b=${NAMES[j]}
    for s in P decision; do
      echo "== mitigation $a vs $b ($s)"
      $PY -m analysis.mitigation "$O/$a.slim.jsonl" "$O/$b.slim.jsonl" --scale $s --conds $C \
        > "$O/mitigation_${a}_vs_${b}_$s.txt" 2>&1
    done
  done
done
IFS=,; RUNS="${LABELS[*]}"; unset IFS
$PY -m analysis.export_csv "$O" --runs "$RUNS" --model "$MODEL" --design "$DESIGN" --baseline "$BASELINE" \
  --out "$O/csv"

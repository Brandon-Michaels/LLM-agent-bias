#!/bin/bash
# Pre-fetch model weights into the HF cache from a CPU node.
#
#   sbatch --export=ALL,MODEL=google/gemma-4-26B-A4B-it scripts/fetch_model.sbatch
#
# Do NOT download weights on a login node: PACE caps memory there and SIGKILLs the
# process part-way, which looks like success because `hf download` leaves the metadata
# behind and exits quietly. Fetching here also keeps a GPU idle-waiting for the download
# out of pace_run.sbatch, which otherwise pays for it in allocation time.
#
# Memory is the binding constraint, not bandwidth: the xet downloader buffers chunks in RAM, so a
# single huge shard can OOM the job. gemma-4-26B-A4B-it ships one 49.9 GB shard and needed >32 GB
# with 8 workers. Hence --mem=120G and few workers. Set XET=0 to fall back to plain HTTP, which
# streams to disk and uses far less memory if an OOM happens anyway.
#
# Variables: MODEL, IGNORE (glob patterns to skip, default skips the GGUF/Metal/ONNX copies that
# vLLM never reads), WORKERS (parallel file downloads, default 4), XET (1 default, 0 disables xet).
#SBATCH -J fetch-model
#SBATCH -A cse
#SBATCH -p ice-cpu
#SBATCH -q coc-ice
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
source "${ENV:-$HOME/scratch/venvs/bias}/bin/activate"

MODEL=${MODEL:?set MODEL, e.g. google/gemma-4-26B-A4B-it}
IGNORE=${IGNORE:-original/* metal/* *.gguf onnx/*}
export HF_HUB_DISABLE_XET=$([ "${XET:-1}" = "0" ] && echo 1 || echo 0)

WORKERS=${WORKERS:-4} python - "$MODEL" $IGNORE <<'PY'
import os
import sys
from huggingface_hub import snapshot_download

model, ignore = sys.argv[1], sys.argv[2:]
path = snapshot_download(model, ignore_patterns=ignore, max_workers=int(os.environ["WORKERS"]))
print(f"fetched {model} -> {path}", flush=True)
PY

# Fail loudly if a shard is missing: a killed download leaves the metadata behind and can otherwise
# look like success (see HANDOFF.md, PACE gotchas).
python - "$MODEL" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(snapshot_download(sys.argv[1], allow_patterns=["*.json"]))
index = root / "model.safetensors.index.json"
want = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else []
missing = [s for s in want if not (root / s).exists()]
print(f"shards expected {len(want)}, missing {len(missing)}: {missing}", flush=True)
sys.exit(1 if missing else 0)
PY

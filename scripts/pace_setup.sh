#!/bin/bash
# One-time setup on PACE: a Python environment with vLLM. Run from the project folder on a login node:
#   bash scripts/pace_setup.sh
# Check `module avail` if the module name below differs on your cluster.
set -euo pipefail

module load anaconda3
ENV=${ENV:-$HOME/scratch/venvs/bias}
python -m venv "$ENV"
source "$ENV/bin/activate"
pip install -U pip
pip install vllm sentence-transformers -r requirements.txt
mkdir -p logs runs

echo "Done. Gemma is gated: accept its license on huggingface.co, then run 'hf auth login' once (or export HF_TOKEN)."

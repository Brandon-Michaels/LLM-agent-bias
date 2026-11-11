#!/bin/bash
# Score granite with and without the BGE query prefix. No LLM calls: the corpus is embedded once
# and only query encoding differs, so this is minutes, not hours.
#
#   sbatch --gres=gpu:l40s:1 scripts/pace_prefix_ablation.sbatch
#
# The prefix ("Represent this sentence for searching relevant passages: ") is a BGE training
# artefact. granite-embedding-english-r2 was never trained with it, and at ~3 words per real query
# the prefix is most of the embedded text, which pulls every query vector toward a common point.
# docs/retrieval_eval.md compared models with the prefix applied throughout and never tested
# prefix-on vs prefix-off.
#SBATCH -J prefix-ablation
#SBATCH -A cse
#SBATCH -p ice-gpu
#SBATCH -q coc-ice
#SBATCH -N 1
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
source "${ENV:-$HOME/scratch/venvs/bias}/bin/activate"
export HF_HOME=${HF_HOME:-$HOME/scratch/hf_cache}
export PYTHONPATH=.
mkdir -p logs docs

python scripts/eval_retrievers.py \
    --dense "${DENSE:-ibm-granite/granite-embedding-english-r2}" \
    --prefix-ablation \
    --runs "${RUNS:-runs/dev_gptoss_t0.jsonl}" \
    ${ARGS:-}

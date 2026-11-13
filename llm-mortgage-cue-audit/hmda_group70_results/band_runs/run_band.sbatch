#!/usr/bin/env bash
#SBATCH -J hmda-band
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 04:30:00
#SBATCH -o /storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/band_runs/slurm-%j.out
module load python/3.12.5 2>/dev/null || true
GPU_UTIL=0.88 BAND_HOURS=3.3 BAND_WORKERS=48 bash /storage/ice1/4/8/bmichaels6/cse8803/hmda_group70_results/band_runs/run_band.sh

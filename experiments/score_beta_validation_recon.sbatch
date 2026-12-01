#!/bin/bash
#SBATCH --job-name=valrecon
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/val_recon_%A_%a.log
# Validation-row reconstruction for the beta selection rule (score_beta_validation_recon.py).
#   sbatch --array=0-15 experiments/score_beta_validation_recon.sbatch
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/score_beta_validation_recon.py --task "$SLURM_ARRAY_TASK_ID" --tasks 16

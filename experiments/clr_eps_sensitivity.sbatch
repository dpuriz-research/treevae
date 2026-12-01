#!/bin/bash
#SBATCH --job-name=clreps
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/clr_eps_sensitivity_%A_%a.log
# Zero-handling sensitivity of the debiased CLR covariance (clr_eps_sensitivity.py).
#   sbatch --array=0-4 experiments/clr_eps_sensitivity.sbatch
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/clr_eps_sensitivity.py --task "$SLURM_ARRAY_TASK_ID" --n-tasks 5

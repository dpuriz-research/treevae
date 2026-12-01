#!/bin/bash
#SBATCH --job-name=ltnval2
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --output=logs/ltn_val2_%x_%A_%a.log
# experiments/validate_ltn_gibbs_v2.py: MODE=geweke (array 0-39) | geweke-collect | recovery (array 0-1) | recovery-score
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} PYTHONUNBUFFERED=1
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/validate_ltn_gibbs_v2.py "$MODE" --chain "${SLURM_ARRAY_TASK_ID:-0}" --pg "${PG:-polyagamma}"

#!/bin/bash
#SBATCH --job-name=covd
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/covd_%A_%a.log
# Debiased covariance rescoring: sbatch --array=0-$((N_TASKS-1)) --export=ALL,N_TASKS=96 experiments/covd.sbatch
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/cov_debiased.py \
    --manifest "${MANIFEST:-experiments/covd_runs.tsv}" --task "$SLURM_ARRAY_TASK_ID" --n-tasks "${N_TASKS:-96}"

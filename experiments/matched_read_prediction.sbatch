#!/bin/bash
#SBATCH --job-name=matched-reads
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-9%4
#SBATCH --output=logs/matched_reads_%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
cohorts=(hmc_qc healthy_nonnewborn)
cohort=${cohorts[SLURM_ARRAY_TASK_ID % 2]}
seed=$((SLURM_ARRAY_TASK_ID / 2))
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
exec /home/dpurizhansky/.conda/envs/genai/bin/python -u experiments/matched_read_prediction.py \
    --cohort "$cohort" --seed "$seed" --out "outputs/conference_pilot_20261122/reads_${SLURM_ARRAY_JOB_ID}"

#!/bin/bash
#SBATCH --job-name=betaprior
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/beta_prior_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/run_beta_schedule_sweep.py \
 --manifest experiments/beta_prior_sweep_runs.tsv --score-root outputs/beta_prior_sweep/_scores \
 --task "${SLURM_ARRAY_TASK_ID:-0}"

#!/bin/bash
#SBATCH --job-name=u_only_latents
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/u_only_latents_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/refresh_u_only_latent_figures.py render --task "${SLURM_ARRAY_TASK_ID:-0}"

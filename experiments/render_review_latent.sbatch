#!/bin/bash
#SBATCH --job-name=thesis_latent
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/review_latent_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
/home/dpurizhansky/.conda/envs/genai/bin/python experiments/render_review_latent.py --task "$SLURM_ARRAY_TASK_ID" --posterior-split "${LATENT_POSTERIOR_SPLIT:-test}"

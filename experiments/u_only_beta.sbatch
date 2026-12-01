#!/bin/bash
#SBATCH --job-name=u_only_beta
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/u_only_beta_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/u_only_beta.py "$PHASE" --task "${SLURM_ARRAY_TASK_ID:-0}"

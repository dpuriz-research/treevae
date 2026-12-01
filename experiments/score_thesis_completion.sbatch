#!/bin/bash
#SBATCH --job-name=thesisclr
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/thesis_clr_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/score_thesis_completion.py \
 --task "${SLURM_ARRAY_TASK_ID:-0}" --tasks "${TASKS:-16}" --scope "${SCOPE:-all}"

#!/bin/bash
#SBATCH --job-name=dtmwarmsc
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/dtm_warmup_score_%A_%a.log
#   sbatch --array=0-5 experiments/score_dtm_warmup.sbatch
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/score_dtm_warmup.py --task "$SLURM_ARRAY_TASK_ID" --tasks 6

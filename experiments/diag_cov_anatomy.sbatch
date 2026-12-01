#!/bin/bash
#SBATCH --job-name=anatomy
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/diag_cov_anatomy_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
run=$(echo "$line" | cut -f1); label=$(echo "$line" | cut -f2)
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/diag_cov_anatomy.py --run "$run" --out "outputs/diag_cov_anatomy/${label}"

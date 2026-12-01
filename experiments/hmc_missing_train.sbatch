#!/bin/bash
#SBATCH --job-name=hmcfill
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/hmc_missing_train_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
CFG=$(awk -F'\t' -v i=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==i{print $1}' experiments/hmc_missing_runs.tsv)
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/train_treevae.py --config "$CFG"

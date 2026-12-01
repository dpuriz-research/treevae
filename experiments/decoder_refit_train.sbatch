#!/bin/bash
#SBATCH --job-name=refit
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/decoder_refit_train_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
CFG=$(awk -F'\t' -v i=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==i{print $1}' experiments/decoder_refit_runs.tsv)
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/train_treevae.py --config "$CFG"

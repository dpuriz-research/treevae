#!/bin/bash
#SBATCH --job-name=etakltrain
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/etakl_train_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
CFG=$(awk -F'\t' -v i=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==i{print $1}' experiments/etakl_runs.tsv)
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/train_treevae.py --config "$CFG"

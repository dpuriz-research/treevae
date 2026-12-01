#!/bin/bash
#SBATCH --job-name=thesisdm3
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/thesis_dm3_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
task=${SLURM_ARRAY_TASK_ID:-0}
row=$(sed -n "$((task+2))p" experiments/thesis_missing_dm_runs.tsv)
IFS=$'\t' read -r study seed <<< "$row"
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/run_dtm_bayes_single.py \
 --model dm --study "$study" --seed "$seed"

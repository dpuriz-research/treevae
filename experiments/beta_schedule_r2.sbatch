#!/bin/bash
#SBATCH --job-name=betasched2
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/beta_schedule_r2_%A_%a.log
# Rounds 2-3 of the anneal-down beta sweep (gen_beta_schedule_r2.py --round N).
#   round 2 (60 tasks): sbatch --array=0-59%8 experiments/beta_schedule_r2.sbatch
#   round 3 (25 tasks): sbatch --array=0-24 --export=ALL,ROUND=3 experiments/beta_schedule_r2.sbatch
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
R=${ROUND:-2}
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/run_beta_schedule_sweep.py \
 --manifest experiments/beta_schedule_r${R}_runs.tsv --score-root outputs/beta_schedules_r${R}/_scores \
 --task "${SLURM_ARRAY_TASK_ID:-0}"

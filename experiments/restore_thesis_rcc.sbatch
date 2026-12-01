#!/bin/bash
#SBATCH --job-name=thesisrcc
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/thesis_restore_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/restore_thesis_rcc.py --mode "$MODE" --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$SHARDS" --manifest "${MANIFEST:-experiments/thesis_rcc_key_runs.tsv}" ${LIMIT:+--limit "$LIMIT"}

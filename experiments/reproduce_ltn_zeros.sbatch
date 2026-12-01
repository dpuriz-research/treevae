#!/bin/bash
#SBATCH --job-name=ltnzeros
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ltn_zeros_%x_%A_%a.log
# Reconstruction of the LTN paper's zero posterior-predictive check (v5 Fig. 10)
# and zero-scaling figure (Fig. 3): experiments/reproduce_ltn_zeros.py.
#   MODE=fit         array 0-1: mixed-model chains     MODE=predict: PPC + R-hat
#   MODE=individual  array 0-1: one-subject chains     MODE=scales:  Fig. 3
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
exec $PY experiments/reproduce_ltn_zeros.py "$MODE" --chain "${SLURM_ARRAY_TASK_ID:-0}"

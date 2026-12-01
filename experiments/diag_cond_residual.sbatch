#!/bin/bash
#SBATCH --job-name=diagcr
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/diag_cond_residual_%A_%a.log
# One run per task: LIST is a file of "<run_dir>\t<label>" lines.
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
run=$(echo "$line" | cut -f1); label=$(echo "$line" | cut -f2)
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/diag_cond_residual.py --run "$run" --out "outputs/diag_cond_residual/${label}.csv"

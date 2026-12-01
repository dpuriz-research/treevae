#!/bin/bash
#SBATCH --job-name=diagu
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/diag_u_source_%A_%a.log
# One run per task: LIST is a file of "<run_dir>\t<label>" lines.
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
run=$(echo "$line" | cut -f1); label=$(echo "$line" | cut -f2)
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/diag_u_source.py --run "$run" --out "outputs/diag_u_source2/${label}.csv"

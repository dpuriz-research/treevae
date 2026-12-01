#!/bin/bash
#SBATCH --job-name=diag
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/diag_%x_%A_%a.log
# One diagnostic script over a list of runs: LIST is a TSV of <run dir> <label>;
# SCRIPT is called with --run <run dir> --out $OUTDIR/<label>$SUFFIX.
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
run=$(echo "$line" | cut -f1); label=$(echo "$line" | cut -f2)
mkdir -p "$OUTDIR"
exec /home/dpurizhansky/.conda/envs/genai/bin/python "$SCRIPT" --run "$run" --out "$OUTDIR/${label}${SUFFIX:-}" ${EXTRA:-}

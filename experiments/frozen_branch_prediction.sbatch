#!/bin/bash
#SBATCH --job-name=ltn-branch
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-4%3
#SBATCH --output=logs/frozen_branch_%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
args=()
label=branch
if [[ -n ${1:-} ]]; then
    args=(--observed-cap "$1")
    label="branch_cap${1}"
fi
exec /home/dpurizhansky/.conda/envs/genai/bin/python -u experiments/frozen_branch_prediction.py \
    --seed "$SLURM_ARRAY_TASK_ID" --order "${BRANCH_ORDER:-80}" "${args[@]}" \
    --out "outputs/conference_pilot_20261122/${label}_${BRANCH_RUN_ID:-$SLURM_ARRAY_JOB_ID}"

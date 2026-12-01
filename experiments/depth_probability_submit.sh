#!/usr/bin/env bash
# Score fixed probability hard cutoffs on all completed high-depth checkpoints.
# Existing exact-cutoff results are reused; only missing scores are computed.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/scratch/midway3/dpurizhansky/microbiome}"
mkdir -p logs outputs/depth_hi/_scores_probability
for cutoff in ${PROBABILITY_CUTOFFS:-0.00001 0.0001 0.001 0.01}; do
  cutoff=$(printf '%g' "$cutoff")
  id=$(sbatch --parsable --account="${ACCOUNT:-pi-marlee}" \
    --partition="${PARTITION:-caslake}" --cpus-per-task=1 --mem=16G \
    --time=08:00:00 --array="0-63%24" --job-name=probcut \
    --output="logs/depth_probability_c${cutoff}_%A_%a.log" \
    --export="ALL,MODE=score,MANIFEST=experiments/depth_probability_runs.tsv,OUTDIR=outputs/depth_hi/_scores_probability,TAGS=temp_T0_c${cutoff},TAIL_TEMP=0,TAIL_CUTOFF=${cutoff},PY=/home/dpurizhansky/.conda/envs/genai/bin/python,OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1" \
    experiments/holdout_score.sbatch)
  echo "fixed probability cutoff ${cutoff}: ${id%%;*}"
done

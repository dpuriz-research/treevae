#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/scratch/midway3/dpurizhansky/microbiome}"
mkdir -p logs outputs/depth_rerun/_scores_probability
for cutoff in ${ROOT_PROBABILITY_CUTOFFS:-1e-06 1e-05 0.0001 0.001 0.01}; do
  id=$(sbatch --parsable --account="${ACCOUNT:-pi-marlee}" --partition="${PARTITION:-caslake}" \
    --cpus-per-task=1 --mem=16G --time=08:00:00 --array="0-$((${ROOT_PROBABILITY_SHARDS:-256}-1))%${ROOT_PROBABILITY_THROTTLE:-96}" \
    --job-name=rootprob --output="logs/root_probability_c${cutoff}_%A_%a.log" \
    --export="ALL,MODE=score,MANIFEST=experiments/root_probability_runs.tsv,OUTDIR=outputs/depth_rerun/_scores_probability,TAGS=temp_T0_c${cutoff},TAIL_TEMP=0,TAIL_CUTOFF=${cutoff},PY=/home/dpurizhansky/.conda/envs/genai/bin/python,OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1" \
    experiments/holdout_score.sbatch)
  echo "root policies, c=${cutoff}: ${id%%;*}"
done

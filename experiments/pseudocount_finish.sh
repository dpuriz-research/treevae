#!/bin/bash
# After the pseudocount training array: score every arm, then rebuild the deck.
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" experiments/cov_debiased.py --manifest experiments/covd_pseudocount_runs.tsv --task "$SLURM_ARRAY_TASK_ID" --n-tasks 16

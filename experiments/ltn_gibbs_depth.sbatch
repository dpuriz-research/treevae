#!/bin/bash
#SBATCH --job-name=ltndepth
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --output=logs/ltn_depth_%A_%a.log
# Depth sensitivity of the single-population Gibbs samplers (experiments/ltn_gibbs_depth.py).
#   MODE=fit    index -> study x depth x cov x chain   (2 x 4 x 2 x 2 = 32)
#   MODE=dtm    index -> study x depth                 (8)
#   MODE=score  index -> study x depth                 (8)
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
STUDIES=(MehtaRS_2018 ZeeviD_2015)
DEPTHS=(1000 10000 100000 1000000)
COVS=(glasso diag)
i=${SLURM_ARRAY_TASK_ID:-0}
case "$MODE" in
  fit)   ch=$((i % 2)); cv=${COVS[$(((i / 2) % 2))]}; d=${DEPTHS[$(((i / 4) % 4))]}; s=${STUDIES[$((i / 16))]}
         exec $PY experiments/ltn_gibbs_depth.py fit --study "$s" --depth "$d" --cov "$cv" --chain "$ch" ;;
  dtm)   exec $PY experiments/ltn_gibbs_depth.py dtm --study "${STUDIES[$((i / 4))]}" --depth "${DEPTHS[$((i % 4))]}" ;;
  score) exec $PY experiments/ltn_gibbs_depth.py score --study "${STUDIES[$((i / 4))]}" --depth "${DEPTHS[$((i % 4))]}" ;;
esac

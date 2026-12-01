#!/bin/bash
#SBATCH --job-name=gibbsvae3
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/gibbs_vae_large_%x_%A_%a.log
# VAE vs Bayesian DTM / LTN on the three largest healthy studies (compare_gibbs_vae_large.py).
#   MODE=dtm      array 0-11: Bayesian DTM for held-out seeds 1-4 (study = i % 3, seed = 1 + i / 3)
#   MODE=compare  score everything available; RENDER=1 also writes the thesis table
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
STUDIES=(LifeLinesDeep_2016 AsnicarF_2021 ZeeviD_2015)
i=${SLURM_ARRAY_TASK_ID:-0}
case "$MODE" in
  dtm)     exec $PY experiments/run_dtm_bayes_single.py --study "${STUDIES[$((i % 3))]}" --seed "$((1 + i / 3))" ;;
  compare) exec $PY experiments/compare_gibbs_vae_large.py ${RENDER:+--render} ;;
esac

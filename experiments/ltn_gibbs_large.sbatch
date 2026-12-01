#!/bin/bash
#SBATCH --job-name=ltnlarge
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ltn_gibbs_large_%A_%a.log
# Paper LTN (Polya-Gamma Gibbs) on the three largest healthy studies, held-out
# seeds 1-4, with the settings of ltn_gibbs_l10.sbatch (lambda 10, logn start,
# 10k iterations, burn 4k, thin 10, two chains). Seed 0 runs in that array.
#   fit:   sbatch --array=0-23 experiments/ltn_gibbs_large.sbatch
#   score: sbatch --array=0-11 --export=ALL,MODE=score --dependency=afterok:<fit> experiments/ltn_gibbs_large.sbatch
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
OUT=outputs/ltn_gibbs_l10
STUDIES=(LifeLinesDeep_2016 AsnicarF_2021 ZeeviD_2015)
i=${SLURM_ARRAY_TASK_ID:-0}
if [ "${MODE:-fit}" = score ]; then
  # 12 tasks: study = i % 3, seed = 1 + i / 3
  exec "$PY" experiments/run_ltn_gibbs_single.py score --study "${STUDIES[$((i % 3))]}" --seed "$((1 + i / 3))" \
       --out-root $OUT --recon-steps 100
fi
# 24 tasks: chain = i % 2, study = (i / 2) % 3, seed = 1 + i / 6
exec "$PY" experiments/run_ltn_gibbs_single.py fit --study "${STUDIES[$(((i / 2) % 3))]}" --seed "$((1 + i / 6))" \
     --chain "$((i % 2))" --lam 10 --init logn --iters 10000 --burn 4000 --thin 10 --out-root $OUT

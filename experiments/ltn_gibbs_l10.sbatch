#!/bin/bash
#SBATCH --job-name=ltnl10
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ltn_l10_%A_%a.log
# Paper LTN (PG Gibbs, lambda=10, logn start, 10k iters) on the healthy cohort's larger
# single studies, two chains each, scored like the per-study VAE fits.
#   MODE=fit    line i of lists/ltn_gibbs_l10_fit.txt   (study chain)
#   MODE=score  line i of lists/ltn_gibbs_l10_score.txt (study)
#   MODE=dtm    line i of lists/ltn_gibbs_l10_new.txt   (study): single-population Bayesian DTM
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
OUT=outputs/ltn_gibbs_l10
i=$((SLURM_ARRAY_TASK_ID + 1))
case "$MODE" in
  fit)   read -r S C < <(sed -n "${i}p" experiments/lists/ltn_gibbs_l10_fit.txt)
         exec $PY experiments/run_ltn_gibbs_single.py fit --study "$S" --chain "$C" --lam 10 --init logn \
              --iters 10000 --burn 4000 --thin 10 --out-root $OUT ;;
  score) S=$(sed -n "${i}p" experiments/lists/ltn_gibbs_l10_score.txt)
         exec $PY experiments/run_ltn_gibbs_single.py score --study "$S" --out-root $OUT --recon-steps 100 ;;
  dtm)   S=$(sed -n "${i}p" experiments/lists/ltn_gibbs_l10_new.txt)
         exec $PY experiments/run_dtm_bayes_single.py --study "$S" ;;
esac

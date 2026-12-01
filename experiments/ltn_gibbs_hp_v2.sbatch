#!/bin/bash
#SBATCH --job-name=ltnhpv2
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ltn_hp_v2_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
STUDIES=(HMP_2012 QinJ_2012 MehtaRS_2018 SchirmerM_2016 ZeeviD_2015 LifeLinesDeep_2016)
task=${SLURM_ARRAY_TASK_ID:-0}
if [ "${MODE:-fit}" = score ]; then
 exec "$PY" experiments/run_ltn_gibbs_single.py score --study "${STUDIES[$task]}" \
   --out-root outputs/ltn_gibbs_lam_hp_v2 --recon-steps 100
fi
exec "$PY" experiments/run_ltn_gibbs_single.py fit --study "${STUDIES[$((task / 2))]}" \
 --chain "$((task % 2))" --lam hp --init logn --iters 10000 --burn 4000 --thin 10 \
 --out-root outputs/ltn_gibbs_lam_hp_v2

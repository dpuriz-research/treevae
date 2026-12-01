#!/bin/bash
#SBATCH --job-name=thesisltn3
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/thesis_ltn3_robust_%A_%a.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
STUDIES=(LifeLinesDeep_2016 AsnicarF_2021 ZeeviD_2015)
task=${SLURM_ARRAY_TASK_ID:-0}
seed=$((task / 6));study=${STUDIES[$(((task / 2) % 3))]};chain=$((task % 2))
output="outputs/ltn_gibbs_three_robust/s${seed}/${study}/chain${chain}.npz"
if [ -f "$output" ]; then exit 0; fi
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/run_ltn_gibbs_single.py fit \
 --study "$study" --seed "$seed" --chain "$chain" --lam 10 --init logn --pg robust \
 --iters 10000 --burn 4000 --thin 10 --out-root outputs/ltn_gibbs_three_robust

#!/bin/bash
#SBATCH --job-name=priorbetatables
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/beta_prior_tables_%j.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/publish_beta_schedule_sweep.py --include-priors --build

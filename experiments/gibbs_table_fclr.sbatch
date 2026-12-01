#!/bin/bash
#SBATCH --job-name=gibbsfclr
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/gibbs_table_fclr_%j.log
# Re-score the three-study Gibbs table with F_CLR added (evaluation only; seeded).
set -euxo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
/home/dpurizhansky/.conda/envs/genai/bin/python experiments/compare_pooled_vae_gibbs.py --render
echo ALL_DONE

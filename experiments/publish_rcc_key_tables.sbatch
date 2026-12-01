#!/bin/bash
#SBATCH --job-name=thesistables
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/thesis_publish_%j.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/publish_rcc_key_tables.py

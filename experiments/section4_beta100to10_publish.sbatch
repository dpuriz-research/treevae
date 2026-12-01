#!/bin/bash
#SBATCH --job-name=sec4_publish
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/section4_beta100to10_publish_%j.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
/home/dpurizhansky/.conda/envs/genai/bin/python experiments/section4_beta100to10.py publish
/home/dpurizhansky/.conda/envs/genai/bin/python experiments/section4_beta100to10.py build

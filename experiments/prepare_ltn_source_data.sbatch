#!/bin/bash
#SBATCH --job-name=ltndiab-prep
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ltn_source_data_%j.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export LD_LIBRARY_PATH=/software/openblas-0.3.29-el8-x86_64/lib:/software/gcc-10.2.0-el8-x86_64/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export R_LIBS_USER="$PWD/outputs/ltn_source_reproduction_20261110/Rlib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec /software/R-4.4.1-el8-x86_64/bin/Rscript experiments/prepare_ltn_source_data.R

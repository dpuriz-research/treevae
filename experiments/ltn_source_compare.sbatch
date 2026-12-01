#!/bin/bash
#SBATCH --job-name=ltnsource-check
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=logs/ltn_source_check_%j.log
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export LD_LIBRARY_PATH=/software/openblas-0.3.29-el8-x86_64/lib:/software/gcc-10.2.0-el8-x86_64/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export R_LIBS_USER="$PWD/outputs/ltn_source_reproduction_20261110/Rlib"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
RS=/software/R-4.4.1-el8-x86_64/bin/Rscript
"$PY" experiments/ltn_source_compare.py prepare
"$RS" experiments/ltn_source_compare.R deterministic
"$PY" experiments/ltn_source_compare.py deterministic
for chain in 0 1; do
 "$RS" experiments/ltn_source_compare.R chain "$chain" 12000
 "$PY" experiments/ltn_source_compare.py chain --chain "$chain" --iters 12000
done
"$PY" experiments/ltn_source_compare.py compare

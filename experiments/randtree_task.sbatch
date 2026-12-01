#!/usr/bin/env bash
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repo root}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
REQUIRE='torch,pandas,sklearn' bash experiments/py.sh experiments/run_randtree_task.py

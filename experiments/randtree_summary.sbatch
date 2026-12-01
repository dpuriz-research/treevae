#!/usr/bin/env bash
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repo root}"
REQUIRE='numpy,pandas' bash experiments/py.sh experiments/summarize_randtree.py

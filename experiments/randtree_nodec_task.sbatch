#!/bin/bash
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/run_randtree_nodec_task.py

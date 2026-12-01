#!/bin/bash
#SBATCH --job-name=ltnvaefull
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ltn_vae_fullcov_%A_%a.log
# Per-study VAE LTN with a full / graphical-lasso psi covariance (configs/treevae/ltn_vae_fullcov),
# trained then scored with the debiased CLR covariance distance (prior mode).
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
CFGS=($(ls configs/treevae/ltn_vae_fullcov/*.json))
cfg=${CFGS[$SLURM_ARRAY_TASK_ID]}
run=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['out_dir'])" "$cfg")
[ -f "$run/best_model.pt" ] || $PY experiments/train_treevae.py --config "$cfg"
exec $PY experiments/cov_debiased.py --run-dir "$run" --mode prior

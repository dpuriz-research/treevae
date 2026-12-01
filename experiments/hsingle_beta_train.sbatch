#!/bin/bash
#SBATCH --job-name=hsbeta
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/hsingle_beta_%A_%a.log
# Annealed-beta single-study LTN VAE (gen_hsingle_beta.py): 120 configs.
# Task i trains lines i, i+N, i+2N, ... of the list; finished runs are skipped.
#   sbatch --array=0-23 --export=ALL,N_TASKS=24 experiments/hsingle_beta_train.sbatch
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=''
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
LIST=${LIST:-experiments/lists/hsingle_beta_train.txt}
N=${N_TASKS:-24}; i=${SLURM_ARRAY_TASK_ID:-0}; fail=0
mapfile -t CFGS < "$LIST"
for ((j=i; j<${#CFGS[@]}; j+=N)); do
  cfg=${CFGS[$j]}
  out=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['out_dir'])" "$cfg")
  if [ -f "$out/best_model.pt" ]; then echo "skip $cfg (trained)"; continue; fi
  echo "train $cfg"
  "$PY" experiments/train_treevae.py --config "$cfg" || { echo "FAILED $cfg"; fail=1; }
done
exit $fail

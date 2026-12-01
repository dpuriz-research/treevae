#!/bin/bash
#SBATCH --job-name=depthlo
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/depth_lo_train_%A_%a.log
# Train one fixed 1k/100k-read config (experiments/gen_depth_lo.py).
# CFGLIST: a file with one config path per line (the untrained ones);
# without it, the config column of experiments/depth_lo_runs.tsv.
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
if [ -n "${CFGLIST:-}" ]; then
  CFG=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CFGLIST")
else
  CFG=$(awk -F'\t' '!/^#/ && $1 != "run_dir"' experiments/depth_lo_runs.tsv | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" | cut -f3)
fi
[ -n "$CFG" ] || { echo "no config for task ${SLURM_ARRAY_TASK_ID}" >&2; exit 1; }
OUT=$(/home/dpurizhansky/.conda/envs/genai/bin/python -c "import json,sys;print(json.load(open(sys.argv[1]))['out_dir'])" "$CFG")
if [ -f "$OUT/best_model.pt" ]; then echo "already trained: $OUT"; exit 0; fi
exec /home/dpurizhansky/.conda/envs/genai/bin/python experiments/train_treevae.py --config "$CFG"

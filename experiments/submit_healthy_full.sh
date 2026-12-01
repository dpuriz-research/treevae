#!/bin/bash
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
manifest=experiments/healthy_full_jobs.tsv
if [[ -s "$manifest" ]]; then cat "$manifest";exit 0;fi
common=(--parsable --account=pi-marlee --partition=caslake --chdir="$PWD")
probe=$(sbatch "${common[@]}" --job-name=hfull_pre --time=01:00:00 --cpus-per-task=4 --mem=16G \
  --output='logs/healthy_full_preflight_%j.log' \
  --export=ALL,CFG=configs/treevae/healthy_full/cmd/s0__healthy_nonnewborn_ltn_nonneural_learned.json,PY=/home/dpurizhansky/.conda/envs/genai/bin/python,OMP_NUM_THREADS=4,MKL_NUM_THREADS=4,OPENBLAS_NUM_THREADS=1 \
  experiments/holdout_preflight.sbatch)
probe=${probe%%;*}
train=$(sbatch "${common[@]}" --job-name=hfull_train --time=03:00:00 --cpus-per-task=4 --mem=16G --array=0-9%10 \
  --dependency="afterok:$probe" --output='logs/healthy_full_train_%A_%a.log' \
  --export=ALL,CFGDIR=configs/treevae/healthy_full/cmd,CFGLIST=configs/treevae/healthy_full/train_configs.txt,IDX_OFFSET=0,PY=/home/dpurizhansky/.conda/envs/genai/bin/python,OMP_NUM_THREADS=4,MKL_NUM_THREADS=4,OPENBLAS_NUM_THREADS=1 \
  experiments/depth_rerun_train.sbatch)
train=${train%%;*}
score=$(sbatch "${common[@]}" --job-name=hfull_score --time=04:00:00 --cpus-per-task=1 --mem=16G --array=0-9%10 \
  --dependency="afterany:$train" --output='logs/healthy_full_score_%A_%a.log' \
  --export=ALL,MODE=score,MANIFEST=experiments/healthy_full_runs.tsv,OUTDIR=outputs/healthy_full/_scores,TAGS=healthy_full,PY=/home/dpurizhansky/.conda/envs/genai/bin/python,OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1 \
  experiments/holdout_score.sbatch)
score=${score%%;*}
printf 'stage\tjob_id\npreflight\t%s\ntraining\t%s\nscoring\t%s\n' "$probe" "$train" "$score" > "$manifest"
cp "$manifest" outputs/thesis_supplements/data/healthy_full_jobs.tsv
cat "$manifest"

#!/bin/bash
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
manifest=experiments/hmc_uncond_jobs.tsv
if [[ -s "$manifest" ]];then cat "$manifest";exit 0;fi
for name in taxonomic_table.csv.gz sample_metadata.tsv projects.csv;do
    [[ -s "hmc_data/$name" ]] || { echo "Missing HMC input: hmc_data/$name" >&2;exit 1; }
done
common=(--parsable --account=pi-marlee --partition=caslake --chdir="$PWD")
probe=$(sbatch "${common[@]}" --job-name=hmcunc_pre --time=01:30:00 --cpus-per-task=4 --mem=64G \
    --output='logs/hmc_uncond_preflight_%j.log' \
    --export=ALL,PY=/home/dpurizhansky/.conda/envs/genai/bin/python,OMP_NUM_THREADS=4,MKL_NUM_THREADS=4,OPENBLAS_NUM_THREADS=1 \
    experiments/hmc_uncond_preflight.sbatch)
probe=${probe%%;*}
train=$(sbatch "${common[@]}" --job-name=hmcunc_train --time=06:00:00 --cpus-per-task=4 --mem=64G --array=0-39%8 \
    --dependency="afterok:$probe" --output='logs/hmc_uncond_train_%A_%a.log' \
    --export=ALL,CFGDIR=configs/treevae/hmc_uncond/hmc,CFGLIST=configs/treevae/hmc_uncond/train_configs.txt,IDX_OFFSET=0,PY=/home/dpurizhansky/.conda/envs/genai/bin/python,OMP_NUM_THREADS=4,MKL_NUM_THREADS=4,OPENBLAS_NUM_THREADS=1 \
    experiments/holdout_train_hmc.sbatch)
train=${train%%;*}
score=$(sbatch "${common[@]}" --job-name=hmcunc_score --time=06:00:00 --cpus-per-task=1 --mem=32G --array=0-39%8 \
    --dependency="afterany:$train" --output='logs/hmc_uncond_score_%A_%a.log' \
    --export=ALL,MODE=score,MANIFEST=experiments/hmc_uncond_runs.tsv,OUTDIR=outputs/hmc_uncond/_scores,TAGS=hmc_uncond,PY=/home/dpurizhansky/.conda/envs/genai/bin/python,OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1 \
    experiments/holdout_score.sbatch)
score=${score%%;*}
printf 'stage\tjob_id\npreflight\t%s\ntraining\t%s\nscoring\t%s\n' "$probe" "$train" "$score" > "$manifest"
cat "$manifest"

#!/bin/bash
#SBATCH --job-name=present10
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/present10_%A_%a.log
# Train one ten-taxon no-zeros cell (experiments/gen_present10.py), then score
# the debiased CLR covariance for generation (tag pc_prior) and reconstruction
# (tag posterior). The thesis's three scorers run afterwards as a separate
# holdout_score.sbatch array over experiments/present10_runs.tsv.
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
ROW=$(awk -F'\t' '!/^#/ && $1 != "run_dir"' experiments/present10_runs.tsv | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
RUN=$(cut -f1 <<<"$ROW"); CFG=$(cut -f3 <<<"$ROW")
[ -f "$RUN/best_model.pt" ] || "$PY" experiments/train_treevae.py --config "$CFG"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" experiments/cov_debiased.py --run-dir "$RUN" --mode prior --tag pc_prior
"$PY" experiments/cov_debiased.py --run-dir "$RUN" --mode posterior --tag posterior
echo "done $RUN"

#!/bin/bash
#SBATCH --job-name=betaladder
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/beta_ladder_%A_%a.log
# Train one heavy-KL LTN (experiments/gen_beta_ladder.py), then score it the
# same way as the beta 2/4/8 runs: prior BC / richness / F / MMD on the
# held-out rows (score_full_healthy_factorial.py) and the debiased covariance
# error for generation (tag pc_prior) and reconstruction (tag posterior).
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
ROW=$(awk -F'\t' -v i=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==i' experiments/beta_ladder_runs.tsv)
CFG=$(cut -f1 <<<"$ROW"); RUN=$(cut -f2 <<<"$ROW")
[ -f "$RUN/best_model.pt" ] || "$PY" experiments/train_treevae.py --config "$CFG"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" experiments/score_full_healthy_factorial.py --run-dir "$RUN" --family ltn
"$PY" experiments/cov_debiased.py --run-dir "$RUN" --mode prior --tag pc_prior
"$PY" experiments/cov_debiased.py --run-dir "$RUN" --mode posterior --tag posterior
echo "done $RUN"

#!/bin/bash
#SBATCH --job-name=betaanneal
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/beta_anneal_%A_%a.log
# Train one start-high LTN (experiments/gen_beta_anneal.py), score it like the beta
# ladder runs, and run the eta study-content diagnostic.
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
ROW=$(awk -F'\t' -v i=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==i' experiments/beta_anneal_runs.tsv)
CFG=$(cut -f1 <<<"$ROW"); RUN=$(cut -f2 <<<"$ROW"); SEED=$(cut -f3 <<<"$ROW"); START=$(cut -f4 <<<"$ROW")
[ -f "$RUN/best_model.pt" ] || "$PY" experiments/train_treevae.py --config "$CFG"
export OMP_NUM_THREADS=4
"$PY" experiments/score_full_healthy_factorial.py --run-dir "$RUN" --family ltn
"$PY" experiments/cov_debiased.py --run-dir "$RUN" --mode prior --tag pc_prior
"$PY" experiments/cov_debiased.py --run-dir "$RUN" --mode posterior --tag posterior
"$PY" experiments/diag_ltn_eta_study.py --run "$RUN" --out "outputs/diag_eta_beta/anneal${START}_s${SEED}" --modes prior,study_mean
echo "done $RUN"

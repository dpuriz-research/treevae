#!/bin/bash
#SBATCH --job-name=detladder
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/detltn_ladder_%A_%a.log
# Train one deterministic-decoder LTN at a heavy KL weight
# (experiments/gen_detltn_ladder.py), score it like the beta 2/4/8 runs, and run
# the u-source diagnostic (u from the prior vs pooled encodings vs a 50-component
# mixture vs the study's own encodings) into outputs/diag_u_source2/.
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
ROW=$(awk -F'\t' -v i=$((SLURM_ARRAY_TASK_ID + 2)) 'NR==i' experiments/detltn_ladder_runs.tsv)
CFG=$(cut -f1 <<<"$ROW"); RUN=$(cut -f2 <<<"$ROW"); SEED=$(cut -f3 <<<"$ROW"); B=$(cut -f4 <<<"$ROW")
[ -f "$RUN/best_model.pt" ] || "$PY" experiments/train_treevae.py --config "$CFG"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" experiments/score_full_healthy_factorial.py --run-dir "$RUN" --family ltn
"$PY" experiments/cov_debiased.py --run-dir "$RUN" --mode prior --tag pc_prior
"$PY" experiments/cov_debiased.py --run-dir "$RUN" --mode posterior --tag posterior
OUT=outputs/diag_u_source2/ltn_det_L64_beta${B}_ladder_s${SEED}.csv
[ -f "$OUT" ] || "$PY" experiments/diag_u_source.py --run "$RUN" --out "$OUT"
echo "done $RUN"

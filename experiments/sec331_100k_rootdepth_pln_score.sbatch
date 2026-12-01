#!/usr/bin/env bash
#SBATCH --job-name=100kpdsc
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 5h: inference only. Per-run cost is dominated by measure 3's cross-validated
# classifier, which scales with the number of batches -- hmc_qc's 322 levels
# measured 8 min 41 s/run against combined4's 3 s. 8 shards so the 14 HMC runs
# spread over ~2 tasks instead of landing on one.
#SBATCH --time=05:00:00
#SBATCH --array=0-7
#SBATCH --output=sec331_100k_rootdepth_pln_score_%A_%a.log
#
# Scores the PLN/PLN-Tree root-count ablation (80 runs).
#
# --no-h2 to match the 277 main-matrix cells, which were all scored that way
# (every one carries h2_fitted=false). Mixing a fitted and an unfitted h2 in one
# table is exactly the vintage problem the 2026-09-08 metric change created.
#
# NOT --overwrite: a run already carrying metrics_paper.json is skipped before
# its bundle is built, so a re-submission after a timeout costs only the
# remainder. The wrapper default would rescore all 80.
set -euo pipefail
for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/evaluate_paper_metrics.sbatch" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: submit from the repo root: cd ~/microbiome && sbatch experiments/sec331_100k_rootdepth_pln_score.sbatch" >&2
  exit 1
fi
export PYTHONUNBUFFERED=1
export RUNS_ROOT="${RUNS_ROOT:-outputs/sec331_100k_rootdepth_pln}"
export COHORTS="${COHORTS:-all}"
export EXTRA="${EXTRA:---no-h2}"

# Scoring before the training arrays finish silently freezes a partial result:
# each shard snapshots the checkpoints that exist when it starts. Fail closed
# so a direct submission cannot repeat that mistake.
N_CHECKPOINTS=$(find "${ROOT}/${RUNS_ROOT}" -type f -name best_model.pt 2>/dev/null | wc -l | tr -d ' ')
if [ "${N_CHECKPOINTS}" -ne 80 ]; then
  echo "FATAL: found ${N_CHECKPOINTS}/80 PLN/PLN-Tree root-depth checkpoints." >&2
  echo "       Submit scoring only after both training arrays finish." >&2
  exit 1
fi
exec bash "${ROOT}/experiments/evaluate_paper_metrics.sbatch"

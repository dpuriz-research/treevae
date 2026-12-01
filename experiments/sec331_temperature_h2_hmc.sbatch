#!/usr/bin/env bash
#SBATCH --job-name=temp_h2_hmc
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-14%8
#SBATCH --output=temperature_h2_hmc_%A_%a.log
#
# LTN temperature h^2, hmc_qc only: 3 draw seeds x 5 controls = 15 cells.
#
# Separate from the cMD array because this cohort is a different size problem:
# 322 batches, so each RDR fit sees ~26.5k rows per side against cMD-4's ~430.
# Measured on the laptop a cell takes 44 s at 4 threads; the memory ask covers
# the 138 MB cached bundle plus the pooled CLR clouds, not the walltime.
set -euo pipefail

COHORTS="hmc_qc"

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/score_ltn_temperature_h2.py" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root; submit from ~/microbiome." >&2
  exit 1
fi
cd "${ROOT}"
export PYTHONUNBUFFERED=1

N=$(REQUIRE='torch, pandas' bash experiments/py.sh \
      experiments/score_ltn_temperature_h2.py --cohorts "${COHORTS}" --count)
if [ "${SLURM_ARRAY_TASK_ID}" = "0" ] && [ "${SLURM_ARRAY_TASK_MAX:-0}" -lt "$((N - 1))" ]; then
  echo "FATAL: --array 0-${SLURM_ARRAY_TASK_MAX} is narrower than the ${N}-cell plan." >&2
  exit 1
fi

REQUIRE='torch, pandas, sklearn' bash experiments/py.sh \
  experiments/score_ltn_temperature_h2.py \
  --cohorts "${COHORTS}" \
  --task-index "${SLURM_ARRAY_TASK_ID}" ${EXTRA:-}

#!/usr/bin/env bash
#SBATCH --job-name=temp_h2_cmd
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --array=0-59%16
#SBATCH --output=temperature_h2_cmd_%A_%a.log
#
# LTN temperature h^2, the four cMD cohorts: 4 x 3 draw seeds x 5 controls = 60.
# No training and no GPU -- each task reloads an existing LTN checkpoint,
# replays that cell's temperature draw, and fits the thesis RDR estimator for
# prior generation and posterior reconstruction. Measured on the laptop: a cMD
# cell takes 3-15 s, so the walltime here is slack, not an estimate.
#
# HMC is a SEPARATE array (sec331_temperature_h2_hmc.sbatch) because its cells
# are ~44 s and 322 batches wide; the aggregate step needs BOTH to have run.
set -euo pipefail

COHORTS="combined4,combined10,disease_nonnewborn,healthy_nonnewborn"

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

# Refuse an --array narrower than the plan, which would silently skip the tail.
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

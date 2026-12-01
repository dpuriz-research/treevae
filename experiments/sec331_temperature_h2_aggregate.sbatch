#!/usr/bin/env bash
#SBATCH --job-name=temp_h2_merge
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=temperature_h2_merge_%j.log
#
# Submit with --dependency=afterok:<temperature-array-job-id>.
set -euo pipefail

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

REQUIRE='torch, pandas, sklearn' bash experiments/py.sh \
  experiments/score_ltn_temperature_h2.py --aggregate

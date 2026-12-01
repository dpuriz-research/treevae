#!/usr/bin/env bash
#SBATCH --job-name=covfrob
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 6h is wide margin: inference only, no classifier probes and no h^2 fit, so a
# run costs its measure-1 and measure-2 draws and nothing else. The worst
# 32-shard slice holds 17 hmc_qc runs plus up to 8 bundle loads (~3.4 min for
# an HMC bundle).
#SBATCH --time=06:00:00
#SBATCH --array=0-31
#SBATCH --output=sec331_covfrob_%A_%a.log
#
# Covariance-Frobenius fidelity (experiments/evaluate_cov_frobenius.py) over the
# thesis manifest (experiments/thesis_runs.tsv), on EXISTING checkpoints. Writes
# <run>/metrics_cov[_T<t>_c<c>].json + metrics_cov_per_batch*.csv per run and
# outputs/_cov_frobenius/metrics_cov_scoreboard*_shard<i>of<n>.csv per task.
# Never touches metrics_paper*.json.
#
# Normally submitted by experiments/cov_frobenius_submit.sh. Knobs, all via the
# environment:
#   TAGS         manifest tags to score (default: every non-temperature tag)
#   TAIL_TEMP    tail temperature, with TAIL_CUTOFF (default 1.0 = off); a
#                temp_* TAGS value must name the same setting
#   COLLECT=1    score nothing: gather the selected runs' JSONs into
#                outputs/_cov_frobenius/metrics_cov_all*.csv, list what is missing
#   EXTRA        extra CLI flags, e.g. --overwrite
#   SCRIPT       the scorer (default experiments/evaluate_cov_frobenius.py;
#                experiments/mmd_submit.sh sets experiments/evaluate_mmd.py,
#                which takes the same flags)
# The shard count is always the array size (SLURM_ARRAY_TASK_COUNT), so a
# narrower --array cannot silently drop runs: each task takes 1/count of them.
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/evaluate_cov_frobenius.py" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root; submit from ~/microbiome." >&2
  exit 1
fi
cd "${ROOT}"

# SLURM writes stdout to a file, so Python would block-buffer it and a healthy
# task can look hung for minutes.
export PYTHONUNBUFFERED=1

TAIL_TEMP="${TAIL_TEMP:-1.0}"
TAIL_CUTOFF="${TAIL_CUTOFF:-0.001}"
ARGS=(--manifest experiments/thesis_runs.tsv
      --tail-temp "${TAIL_TEMP}" --tail-cutoff "${TAIL_CUTOFF}")
[ -n "${TAGS:-}" ] && ARGS+=(--tags "${TAGS}")
if [ "${COLLECT:-0}" = 1 ]; then
  ARGS+=(--collect)
else
  ARGS+=(--shard "${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}")
fi

SCRIPT="${SCRIPT:-experiments/evaluate_cov_frobenius.py}"
echo "${SCRIPT##*/}  host $(hostname)  $(date "+%Y-%m-%dT%H:%M:%S")  args ${ARGS[*]} ${EXTRA:-}"
REQUIRE='torch, pandas, sklearn' bash experiments/py.sh \
  "${SCRIPT}" "${ARGS[@]}" ${EXTRA:-}
echo "finished $(date "+%Y-%m-%dT%H:%M:%S")"

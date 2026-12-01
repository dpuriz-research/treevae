#!/usr/bin/env bash
#SBATCH --job-name=s331temp
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-7%8
#SBATCH --output=sec331_100k_temperature_%A_%a.log
#
# Re-score the 115 main-matrix mhattn checkpoints in outputs/sec331_100k at
# one tail temperature. TAIL_TEMP and TAIL_CUTOFF are supplied by the submit
# helper. This is inference only and never mutates a checkpoint.
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/evaluate_paper_metrics.py" ]; then
    ROOT="${cand}"
    break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root; submit from ~/microbiome." >&2
  exit 1
fi
cd "${ROOT}"

: "${TAIL_TEMP:?TAIL_TEMP is required}"
: "${TAIL_CUTOFF:?TAIL_CUTOFF is required}"
NSHARD="${NSHARD:-8}"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
NAME_RE='^.+_(plntree|pln|ltn|ln|dtm|dm)(_(diag|lowrank|full|glasso1|glasso10|glasso100))?_uzmhattn$'

export PYTHONUNBUFFERED=1
REQUIRE='torch, pandas, sklearn' bash experiments/py.sh \
  experiments/evaluate_paper_metrics.py \
  --cohorts all \
  --runs-root outputs/sec331_100k \
  --name-regex "${NAME_RE}" \
  --shard "${IDX}/${NSHARD}" \
  --tail-temp "${TAIL_TEMP}" \
  --tail-cutoff "${TAIL_CUTOFF}" \
  --no-h2

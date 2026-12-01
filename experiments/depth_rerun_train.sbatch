#!/usr/bin/env bash
#SBATCH --job-name=depthrr
# RCC Midway3 defaults. --account is per-user and has no safe default, so the
# submitter (experiments/depth_rerun_submit.sh) always passes it on the CLI,
# where it overrides this header, as do --partition/--time.
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# 3h: the held-out cMD sweep's own budget (cMD bundles are <=10k x 150).
#SBATCH --time=03:00:00
#SBATCH --output=depth_rerun_train_%A_%a.log
#
# cMD ROOT-COUNT RE-RUN: one task per config in configs/treevae/depth_rerun/cmd
# (experiments/gen_cmd_depth_rerun.py). Normally submitted in chunks by
#   ./experiments/depth_rerun_submit.sh train
# which passes CFGLIST (the still-untrained configs) + IDX_OFFSET. A thin
# wrapper around gold.sbatch (repo discovery, python search, model routing,
# skip-if-trained); only this header and the two guards below are its own.
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/gold.sbatch" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root; submit from it:" >&2
  echo "  cd /scratch/midway3/\$USER/microbiome && ./experiments/depth_rerun_submit.sh train" >&2
  exit 1
fi
export PYTHONUNBUFFERED=1
export CFGDIR="${CFGDIR:-configs/treevae/depth_rerun/cmd}"

if find "${ROOT}/${CFGDIR}" -maxdepth 1 -name '* 2.json' | grep -q .; then
  echo "FATAL: sync-client duplicates in ${CFGDIR}; delete them:" >&2
  echo "  find ${CFGDIR} -name '* 2.json' -delete" >&2
  exit 1
fi
if grep -L '"holdout"' "${ROOT}/${CFGDIR}"/*.json | grep -q .; then
  echo "FATAL: configs in ${CFGDIR} without a holdout split:" >&2
  grep -L '"holdout"' "${ROOT}/${CFGDIR}"/*.json | head -3 >&2
  exit 1
fi

exec bash "${ROOT}/experiments/gold.sbatch"

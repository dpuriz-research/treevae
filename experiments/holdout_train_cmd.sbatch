#!/usr/bin/env bash
#SBATCH --job-name=holdcmd
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 3h: the 100k cMD sweep's own budget. Holdout cells fit on ~60% of the rows
# (70% train, of which val_frac=0.15 is held for early stopping) instead of
# 85%, so each is shorter than its source run.
#SBATCH --time=03:00:00
#SBATCH --array=0-3219%16
#SBATCH --output=holdout_train_cmd_%A_%a.log
#
# HELD-OUT REPLICATES, CMD: every current-table run x 5 seeds, each trained on
# a study-stratified 70% of its cohort (configs/treevae/holdout/cmd, written by
# experiments/gen_holdout_configs.py). Every out_dir is under outputs/holdout/,
# so no existing run is touched, and gold.sbatch skips any cell whose
# best_model.pt already exists -- resubmitting picks up only what is missing.
#
# The array is larger than the QOS submit limit, so submit it in chunks:
#   ./experiments/holdout_submit.sh train          # both loaders, chunked
# This is a thin wrapper around gold.sbatch (repo discovery, python search,
# model routing, skip-if-trained); only the #SBATCH header is its own.
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/gold.sbatch" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root. Submit from it:" >&2
  echo "  cd ~/microbiome && ./experiments/holdout_submit.sh train" >&2
  exit 1
fi
export PYTHONUNBUFFERED=1
export CFGDIR="${CFGDIR:-configs/treevae/holdout/cmd}"

# A sync-client "<name> 2.json" copy would reindex the array and train a second
# model into the same out_dir (CLAUDE.md, the sec331 duplicate-config incident).
if find "${ROOT}/${CFGDIR}" -maxdepth 1 -name '* 2.json' | grep -q .; then
  echo "FATAL: sync-client duplicates in ${CFGDIR}; delete them:" >&2
  echo "  find ${CFGDIR} -name '* 2.json' -delete" >&2
  exit 1
fi
# Every config here must carry a holdout split; anything else would train on
# the test rows under a name that claims it did not.
if grep -L '"holdout"' "${ROOT}/${CFGDIR}"/*.json | grep -q .; then
  echo "FATAL: configs in ${CFGDIR} without a holdout split:" >&2
  grep -L '"holdout"' "${ROOT}/${CFGDIR}"/*.json | head -3 >&2
  exit 1
fi

exec bash "${ROOT}/experiments/gold.sbatch"

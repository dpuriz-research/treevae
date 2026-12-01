#!/usr/bin/env bash
#SBATCH --job-name=score_vamp
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=score_vamp_%j.log
#
# VAMP-mode scoring as an ADDITIONAL comparison point alongside the existing
# prior-mode metrics.json, for exactly the runs the current deck plots read
# from (docs/plot_eval_measures.py's zoo_cell(), docs/plot_loss_mode.py's
# gold_core()). Does NOT touch metrics.json/metrics_per_batch.csv — those
# stay prior-only. Writes metrics_vamp.json / metrics_per_batch_vamp.csv
# alongside them. See docs/score_vamp_comparison.py's module docstring.
#
# disease_nonnewborn's 16 cells and combined4's 8 cells were already scored
# locally (cMD data, no hmc_data/ dependency). This job is really just for
# hmc_qc's 16 cells + the lone hmc_qc_ln_elbo gold-core cell, but it re-runs
# --overwrite=false against the full plan, so it's a no-op to redo the ones
# already done — safe to submit as-is.
#
# Submit from the repo root, after ./sync_to_dsi.sh:
#   sbatch docs/score_vamp_comparison.sbatch
# Pull results back with ./sync_from_dsi.sh (metrics_vamp.json /
# metrics_per_batch_vamp.csv live under outputs/gold/, already covered).
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/docs/score_vamp_comparison.py" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root." >&2
  echo "       Submit from the repo root, or: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi
cd "${ROOT}"

echo "=============================================================="
echo "score_vamp_comparison  host $(hostname)  $(date "+%Y-%m-%dT%H:%M:%S")"
echo "repo ${ROOT}"

# python: search $HOME first — node images differ across DSI (see gold.sbatch
# for the incident this guards against: half an array died silently on nodes
# whose system python lacked torch).
CANDIDATES=()
[ -n "${PY:-}" ] && CANDIDATES+=("${PY}")
[ -n "${CONDA_PREFIX:-}" ] && CANDIDATES+=("${CONDA_PREFIX}/bin/python")
for env_glob in "${HOME}"/miniconda3/envs/*/bin/python \
                "${HOME}"/anaconda3/envs/*/bin/python \
                "${HOME}"/.conda/envs/*/bin/python \
                "${HOME}"/mambaforge/envs/*/bin/python \
                "${HOME}"/miniforge3/envs/*/bin/python; do
  [ -x "${env_glob}" ] && CANDIDATES+=("${env_glob}")
done
for base in "${HOME}"/miniconda3/bin/python "${HOME}"/anaconda3/bin/python; do
  [ -x "${base}" ] && CANDIDATES+=("${base}")
done
CANDIDATES+=(python3 python)

PY=""
for c in "${CANDIDATES[@]}"; do
  command -v "$c" >/dev/null 2>&1 || continue
  if "$c" -c 'import torch, pandas, scipy, sklearn' >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "${PY}" ]; then
  echo "FATAL: no python with torch+pandas+scipy+sklearn on node $(hostname)." >&2
  echo "       Tried: ${CANDIDATES[*]}" >&2
  exit 1
fi
echo "python ${PY}  ($("${PY}" --version 2>&1))"

"${PY}" docs/score_vamp_comparison.py --dry-run
"${PY}" docs/score_vamp_comparison.py

echo "done  $(date "+%Y-%m-%dT%H:%M:%S")"

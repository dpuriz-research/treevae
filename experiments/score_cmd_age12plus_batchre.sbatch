#!/usr/bin/env bash
#SBATCH --job-name=score_batchre
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=score_batchre_%j.log
#
# Evaluates every completed cell of the cmd_age12plus_batchre_local_20260824
# sweep (48 cells: {ltn,dtm,dm,ln} x {nogate,gate} x {linear,xattn1,mhattn}
# x {mlp,uz} latent batch-random-effect conditioner) and folds the results
# into outputs/local/cmd_age12plus_batchre_20260824/sweep_summary.csv.
#
# Single non-array job: experiments/score_cmd_age12plus_batchre_sweep.py
# already loops over all 48 configs itself and is resumable (skips any run
# whose evaluation/alpha_by_batch.csv is already newer than its
# best_model.pt), so re-submitting this job is always safe.
#
# Run this AFTER the training array (experiments/gold.sbatch with
# CFGDIR=configs/treevae/cmd_age12plus_batchre_local_20260824) has produced
# best_model.pt for the cells you care about. To chain them automatically:
#
#   sync_to_dsi.sh
#   TRAIN_JOBID=$(sbatch --parsable --array=0-47%16 \
#       --export=ALL,CFGDIR=configs/treevae/cmd_age12plus_batchre_local_20260824 \
#       --job-name=batchre --output=batchre_%A_%a.log \
#       experiments/gold.sbatch)
#   sbatch --dependency=afterany:${TRAIN_JOBID} \
#       experiments/score_cmd_age12plus_batchre.sbatch
#
# --dependency=afterany runs this once every array task has finished or
# failed, not just the first — a partial training run (some cells failing)
# still lets this job score whatever DID complete.
#
# Pull results back with (repo root, local machine):
#   ssh dpurizhansky@login.ds.uchicago.edu \
#     'cat ~/microbiome/outputs/local/cmd_age12plus_batchre_20260824/sweep_summary.csv' \
#     > outputs/local/cmd_age12plus_batchre_20260824/sweep_summary.csv
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/score_cmd_age12plus_batchre_sweep.py" ]; then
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
echo "score_cmd_age12plus_batchre  host $(hostname)  $(date "+%Y-%m-%dT%H:%M:%S")"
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
  if "$c" -c 'import torch, pandas' >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "${PY}" ]; then
  echo "FATAL: no python with torch+pandas on node $(hostname)." >&2
  echo "       Tried: ${CANDIDATES[*]}" >&2
  exit 1
fi
echo "python ${PY}  ($("${PY}" --version 2>&1))"

"${PY}" experiments/score_cmd_age12plus_batchre_sweep.py

echo "done  $(date "+%Y-%m-%dT%H:%M:%S")"

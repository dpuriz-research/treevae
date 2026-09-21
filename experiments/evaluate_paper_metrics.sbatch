#!/usr/bin/env bash
#SBATCH --job-name=paper_metrics
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=paper_metrics_%A_%a.log
#
# Ground Truth Evaluation / Generative Fidelity / Batch Predictability --
# experiments/evaluate_paper_metrics.py, scored against ALREADY-TRAINED
# checkpoints (inference only, no training).
#
# --cohorts globs EVERY run dir under $RUNS_ROOT/<cohort>/*/best_model.pt,
# not just the GOLD/best cells -- on disk that's 504 ACTIVE_MODEL_TYPES-eligible
# checkpoints across the three cohorts (264 combined4 + 115 disease_nonnewborn +
# 125 healthy_nonnewborn). Bundle caching USED to be keyed on the whole config
# dict and therefore almost never hit; it is now keyed on
# treevae.bundle_signature (exactly the keys load_bundle reads), so a sweep that
# varies only model/uz_type/psi_cov/enc_cov loads each cohort ONCE. Measured
# per-run cost (bundle+model+all 3 stages), isolated on an unloaded machine:
# combined4 ~5s, healthy_nonnewborn ~37s, disease_nonnewborn ~50s -- dominated
# by batch_predictability's sklearn CV, which scales with n_batches. Serial
# total is ~3.3h, hence --time=05:00:00 here for margin. One task, not an
# array -- see hmc_qc_eval.sbatch's own comment for why THAT one is sharded.
# To finish faster, submit the three cohorts as separate jobs instead (they
# run in parallel and the two slow ones drop to ~1.5h each):
#   sbatch --export=ALL,COHORTS=combined4,EXTRA=--overwrite experiments/evaluate_paper_metrics.sbatch
#   sbatch --export=ALL,COHORTS=disease_nonnewborn,EXTRA=--overwrite experiments/evaluate_paper_metrics.sbatch
#   sbatch --export=ALL,COHORTS=healthy_nonnewborn,EXTRA=--overwrite experiments/evaluate_paper_metrics.sbatch
#
# Submit from the repo root, after ./sync_to_dsi.sh:
#   sbatch experiments/evaluate_paper_metrics.sbatch
# Narrow the cohort list or add --overwrite via EXTRA:
#   sbatch --export=ALL,COHORTS=combined4 experiments/evaluate_paper_metrics.sbatch
#   sbatch --export=ALL,EXTRA=--overwrite experiments/evaluate_paper_metrics.sbatch
#
# Writes <run>/metrics_paper.json per run plus
# outputs/gold/_paper_metrics_scoreboard.csv. Pull back with
# ./sync_from_dsi.sh --scores-only (metrics_paper.json is NOT *.pt/parquet, so
# --slim also carries it).
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/evaluate_paper_metrics.py" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root." >&2
  echo "       Submit from the repo root (cd ~/microbiome && sbatch experiments/evaluate_paper_metrics.sbatch)" >&2
  echo "       or pass it explicitly: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi
cd "${ROOT}"

echo "=============================================================="
echo "paper_metrics   host $(hostname)   $(date "+%Y-%m-%dT%H:%M:%S")"
echo "repo ${ROOT}"

# ── python: search $HOME first; the DSI node images differ (see gold.sbatch) ──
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
echo "python search (node $(hostname)):"
for c in "${CANDIDATES[@]}"; do
  if ! command -v "$c" >/dev/null 2>&1; then
    echo "    -  ${c}: not found"; continue
  fi
  if "$c" -c 'import torch, pandas, sklearn' >/dev/null 2>&1; then
    echo "    OK ${c}"; PY="$c"; break
  fi
  echo "    -  ${c}: present but missing torch/pandas/sklearn"
done
if [ -z "${PY}" ]; then
  echo "FATAL: no python with torch+pandas+sklearn on node $(hostname)." >&2
  echo "       Tried: ${CANDIDATES[*]}" >&2
  exit 1
fi
echo "python ${PY}  ($("${PY}" --version 2>&1))"
echo "=============================================================="

# RUNS_ROOT selects which tree of trained runs to score (outputs/gold by
# default; the section-3.3.1 sweep writes outputs/sec331). COHORTS="all" scores
# every cohort directory under it.
COHORTS="${COHORTS:-combined4,disease_nonnewborn,healthy_nonnewborn}"
# Defaults to the sec331 sweep, NOT outputs/gold: gold is not part of this work
# and nothing here should write into it by accident.
RUNS_ROOT="${RUNS_ROOT:-outputs/sec331}"

# Sharding: submit as an ARRAY and each task scores its own contiguous slice of
# the run list, writing its own _paper_metrics_scoreboard_shard<i>of<n>.csv.
# Contiguous (not strided) so one cohort's runs stay in one shard and share its
# bundle. Without --array this is a single unsharded task, exactly as before.
# NB the ${arr[@]+"${arr[@]}"} guard below, matching sync_from_dsi.sh: under
# `set -u`, expanding an EMPTY array as "${arr[@]}" is an unbound-variable error
# on bash < 4.4, which is what the login/compute images may still ship.
SHARD_ARG=()
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  NSHARD="${NSHARD:-${SLURM_ARRAY_TASK_COUNT:-1}}"
  SHARD_ARG=(--shard "${SLURM_ARRAY_TASK_ID}/${NSHARD}")
  echo "shard ${SLURM_ARRAY_TASK_ID}/${NSHARD}"
fi

echo "runs-root ${RUNS_ROOT}   cohorts ${COHORTS}"

"${PY}" "${ROOT}/experiments/evaluate_paper_metrics.py" \
    --cohorts "${COHORTS}" \
    --runs-root "${RUNS_ROOT}" \
    ${SHARD_ARG[@]+"${SHARD_ARG[@]}"} \
    ${EXTRA:-}

echo "finished $(date "+%Y-%m-%dT%H:%M:%S")"

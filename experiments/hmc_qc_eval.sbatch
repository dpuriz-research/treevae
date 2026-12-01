#!/usr/bin/env bash
#SBATCH --job-name=hmc_qc_eval
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --output=hmc_qc_eval_%A_%a.log
#
# COMPREHENSIVE EVALUATION OF EVERY TRAINED hmc_qc MODEL.
#
# score_zoo.py scores every run directory under outputs/gold/hmc_qc/ that has a
# best_model.pt -- gold-core, _best_, arch/goldstd/unified/zoo/ltnlr sweeps,
# _cfm, _mbgan, the psicov/n1000 cells -- writing metrics.json and
# metrics_per_batch.csv per run (h2 + MMD2 + per-batch richness/Shannon/Simpson/
# effective-rank/CLR-displacement, real vs generated).
#
# WHY SHARDED, unlike score_zoo.sbatch (which is one task per COHORT):
# there are 100+ trained hmc_qc runs on this checkout, and hmc_qc is the most
# expensive cohort in the project (~102k samples, the two-pass chunked 168k x
# 4,680 loader). One task would not finish inside the 12h partition cap. Each
# shard rebuilds the bundle once (minutes) and then amortises it over its own
# ~1/8 of the runs, so the redundant cost is 8 bundle builds, not 100.
#
# STRIPED, not blocked (plan[i::n]): runs are sorted by name, so contiguous
# blocks would put all of one sweep -- and therefore all of one cost profile --
# in a single task. Striping mixes cheap and expensive cells across shards.
#
# gen-mode=prior always, per standing instruction: never score VAMP against
# prior-drawn samples.
#
# Check the run count BEFORE submitting, and size --array to it:
#   ls -d outputs/gold/hmc_qc/*/best_model.pt | wc -l
# Roughly 12-15 runs per shard is a comfortable target.
#
# Submit from the repo root, after ./sync_to_dsi.sh:
#   cd ~/microbiome && sbatch experiments/hmc_qc_eval.sbatch
# Add --overwrite to re-score runs that already have an up-to-date metrics.json:
#   sbatch --export=ALL,EXTRA=--overwrite experiments/hmc_qc_eval.sbatch
#
# Each shard writes outputs/gold/_zoo_scoreboard_shard<i>of<n>.csv; the per-run
# metrics.json files are complete on their own. Merge the roll-ups with:
#   python -c "import pandas as pd,glob;
#   pd.concat([pd.read_csv(f) for f in glob.glob('outputs/gold/_zoo_scoreboard_shard*.csv')]
#   ).to_csv('outputs/gold/_hmc_qc_scoreboard.csv',index=False)"
#
# Pull results back with ./sync_from_dsi.sh (outputs/ only).
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/score_zoo.py" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root." >&2
  echo "       Submit from the repo root (cd ~/microbiome && sbatch experiments/hmc_qc_eval.sbatch)" >&2
  echo "       or pass it explicitly: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi
cd "${ROOT}"

IDX=${SLURM_ARRAY_TASK_ID:-0}
NSHARD=${NSHARD:-${SLURM_ARRAY_TASK_COUNT:-8}}

echo "=============================================================="
echo "hmc_qc_eval shard ${IDX}/${NSHARD}   host $(hostname)   $(date "+%Y-%m-%dT%H:%M:%S")"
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

# ── the runs must EXIST: an empty cohort dir is a deployment error, not a no-op ─
# COHORT selects which outputs/gold/<cohort>/ directory to score. Defaults to the
# main hmc_qc zoo; set it to score a sibling sweep that shares the SAME cohort
# definition, e.g. COHORT=hmc_qc_sparsity for the gate x count_depth sweep.
# score_zoo.py caches bundles by config signature, so one load covers every run.
COHORT="${COHORT:-hmc_qc}"
COHDIR="${ROOT}/outputs/gold/${COHORT}"
if [ ! -d "${COHDIR}" ]; then
  echo "FATAL: ${COHDIR} does not exist -- no trained ${COHORT} runs on this checkout." >&2
  echo "       Train them first (experiments/gold.sbatch) or sync outputs/ over." >&2
  exit 1
fi
NRUN=$(find "${COHDIR}" -maxdepth 2 -name best_model.pt | wc -l | tr -d ' ')
if [ "${NRUN}" -eq 0 ]; then
  echo "FATAL: no best_model.pt under ${COHDIR}." >&2
  exit 1
fi
echo "${COHORT} runs found: ${NRUN}   -> ~$(( (NRUN + NSHARD - 1) / NSHARD )) per shard"
echo "=============================================================="

SCORE_ARGS=(--cohorts "${COHORT}" --gen-mode prior)
if [ "${NO_SHARD:-0}" != "1" ]; then
  SCORE_ARGS+=(--shard "${SHARD_SPEC:-${IDX}/${NSHARD}}")
fi
[ -n "${NAME_FILTER:-}" ] && SCORE_ARGS+=(--name-filter "${NAME_FILTER}")
[ -n "${NAME_REGEX:-}" ] && SCORE_ARGS+=(--name-regex "${NAME_REGEX}")
[ -n "${SCOREBOARD_TAG:-}" ] && SCORE_ARGS+=(--scoreboard-tag "${SCOREBOARD_TAG}")

"${PY}" "${ROOT}/experiments/score_zoo.py" \
    "${SCORE_ARGS[@]}" \
    ${EXTRA:-}

echo "shard ${IDX} finished $(date "+%Y-%m-%dT%H:%M:%S")"

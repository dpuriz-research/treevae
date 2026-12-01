#!/usr/bin/env bash
#SBATCH --job-name=score_zoo
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --output=score_zoo_%A_%a.log
#
# COMPREHENSIVE PER-BATCH RE-SCORE — one SLURM task per cohort, all currently
# trained checkpoints under outputs/gold/<cohort>/, every gen-mode=prior (never
# VAMP, per standing instruction), with --overwrite so every run picks up the
# new per-batch diversity columns (richness/Shannon/Simpson/effective-rank/
# CLR-displacement, real vs generated) added to eval_metrics.per_batch_diversity
# alongside the existing h2/MMD2 -- this is the "all meaningful measures" pass.
#
# hmc_denovo is DELIBERATELY excluded (dropped this project in favor of
# hmc_qc; see score_zoo.py's COHORT_ORDER / CAPPED sets, which no longer
# mention it). If outputs/gold/hmc_denovo/ exists on this checkout, it is
# leftover from an old sync and should be deleted, not scored.
#
# One task per COHORT, not per run, because score_zoo.py loads each cohort's
# data bundle ONCE and reuses it across every run for that cohort -- splitting
# further would reload the same ~30s-per-cohort (minutes on the two large cMD
# cohorts) bundle build redundantly per task for no parallelism benefit beyond
# what 8 cohorts already gives.
#
# Submit from the repo root, after ./sync_to_dsi.sh:
#   sbatch experiments/score_zoo.sbatch
# Pull results back with ./sync_from_dsi.sh (metrics.json / metrics_per_batch.csv
# / outputs/gold/_zoo_scoreboard.csv all live under outputs/, already covered).
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/score_zoo.py" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root." >&2
  echo "       Submit from the repo root, or: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi
cd "${ROOT}"

# cohorts ordered cheapest-first (matches score_zoo.py's own COHORT_ORDER),
# so a narrowed --array=0-N still runs the fast cohorts first if truncated.
# RUNS_ROOT selects the tree of trained runs (added 2026-09-08). Default is the
# historical outputs/gold; the sec331 sweeps live elsewhere:
#   RUNS_ROOT=outputs/sec331           COHORTS="combined4 combined10 ..." sbatch ...
# COHORTS is overridable for the same reason -- the sec331 cohort set is not the
# gold one (it has combined10 and no single-study cohorts).
RUNS_ROOT="${RUNS_ROOT:-outputs/sec331}"
# Discover the cohorts present under RUNS_ROOT rather than hardcoding the gold
# list: the sec331 roots carry combined10 (never in that list) and none of the
# single-study cohorts, so a fixed list both skips real work and wastes tasks.
if [ -n "${COHORTS:-}" ]; then
  read -r -a COHORTS <<<"${COHORTS}"
else
  COHORTS=()
  for d in "${RUNS_ROOT}"/*/; do
    [ -d "$d" ] || continue
    b="$(basename "$d")"
    case "$b" in _*) continue;; esac
    COHORTS+=("$b")
  done
fi
if [ "${#COHORTS[@]}" -eq 0 ]; then
  echo "FATAL: no cohort directories under ${RUNS_ROOT}" >&2; exit 1
fi

# SHARD_COHORT: put the WHOLE array on ONE cohort, split into --shard slices,
# instead of one task per cohort. Needed because a cohort can be too big for a
# single task: outputs/sec331_pln's hmc_qc is 19 runs of the REWRITTEN PLN /
# PLN-Tree, which generate through a per-level Markov chain (PLN-Tree) or a KxK
# Cholesky (PLN, K=130) rather than one decoder pass -- and run_rdr fits a
# discriminator 3 folds x 300 epochs PER RUN on top of that. It exceeded the
# 12 h limit as one task (2026-09-09). Sharding changes no metric: each slice
# scores a disjoint subset and writes its own roll-up.
#
#   RUNS_ROOT=outputs/sec331_pln SHARD_COHORT=hmc_qc sbatch --array=0-3 ...
if [ -n "${SHARD_COHORT:-}" ]; then
  COHORT="${SHARD_COHORT}"
  NSHARD="${NSHARD:-${SLURM_ARRAY_TASK_COUNT:-1}}"
  IDX=${SLURM_ARRAY_TASK_ID:-0}
  if (( IDX >= NSHARD )); then
    echo "task ${IDX} is beyond the ${NSHARD} shards -- nothing to do"; exit 0
  fi
  echo "SHARD MODE: cohort ${COHORT}, shard ${IDX}/${NSHARD}"
  SHARD_ARGS=(--shard "${IDX}/${NSHARD}")
  TAG="${COHORT}_shard${IDX}of${NSHARD}"
  COHORTS=("${COHORT}")
fi

echo "cohorts under ${RUNS_ROOT}: ${COHORTS[*]}  (${#COHORTS[@]} tasks needed)"
IDX=${SLURM_ARRAY_TASK_ID:-0}
if [ -z "${SHARD_COHORT:-}" ]; then
  if (( IDX >= ${#COHORTS[@]} )); then
    echo "task ${IDX} is beyond the ${#COHORTS[@]} cohorts — nothing to do"
    exit 0
  fi
  COHORT="${COHORTS[$IDX]}"
  TAG="${COHORT}"
  SHARD_ARGS=()
fi

echo "=============================================================="
echo "score_zoo task ${IDX}  cohort=${COHORT}  host $(hostname)  $(date "+%Y-%m-%dT%H:%M:%S")"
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
  if "$c" -c 'import torch, pandas, scipy' >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "${PY}" ]; then
  echo "FATAL: no python with torch+pandas+scipy on node $(hostname)." >&2
  echo "       Tried: ${CANDIDATES[*]}" >&2
  exit 1
fi
echo "python ${PY}  ($("${PY}" --version 2>&1))"

if [ -d "${RUNS_ROOT}/hmc_denovo" ]; then
  echo "WARNING: ${RUNS_ROOT}/hmc_denovo/ exists (stale leftover) — not scored by this job." >&2
fi

N_RUNS=$(find "${RUNS_ROOT}/${COHORT}" -maxdepth 2 -name best_model.pt 2>/dev/null | wc -l | tr -d ' ')
echo "cohort ${COHORT}: ${N_RUNS} checkpoints found"

echo "runs-root ${RUNS_ROOT}"
"${PY}" experiments/score_zoo.py \
  --runs-root "${RUNS_ROOT}" \
  --cohorts "${COHORT}" \
  --scoreboard-tag "${TAG}" \
  ${SHARD_ARGS[@]+"${SHARD_ARGS[@]}"} \
  --gen-mode prior \
  --overwrite \
  --device cpu

echo "task ${IDX} (${COHORT}) finished $(date "+%Y-%m-%dT%H:%M:%S")"

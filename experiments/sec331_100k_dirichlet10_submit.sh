#!/usr/bin/env bash
# Train and score the three dimension-10 Dirichlet prior arms.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DRY=0
DO_TRAIN=1
DO_SCORE=1
THROTTLE_CMD="${THROTTLE_CMD:-16}"
THROTTLE_HMC="${THROTTLE_HMC:-8}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run|-n) DRY=1 ;;
    --train-only) DO_SCORE=0 ;;
    --score-only) DO_TRAIN=0 ;;
    -h|--help)
      sed -n '1,24p' "$0"
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

CMD_DIR="configs/treevae/sec331_100k_dirichlet10/cmd"
HMC_DIR="configs/treevae/sec331_100k_dirichlet10/hmc"

expect_count() {
  local dir="$1" expected="$2" got
  got="$(find "${dir}" -maxdepth 1 -name '*.json' | wc -l | tr -d ' ')"
  if [ "${got}" != "${expected}" ]; then
    echo "FATAL: ${dir} has ${got} configs; expected ${expected}." >&2
    exit 1
  fi
}

expect_count "${CMD_DIR}" 72
expect_count "${HMC_DIR}" 18

submit_train() {
  local label="$1" dir="$2" last="$3" throttle="$4" wall="$5" log="$6"
  if [ "${DRY}" = 1 ]; then
    echo "sbatch --array=0-${last}%${throttle} --export=ALL,CFGDIR=${dir} experiments/gold.sbatch" >&2
    echo "DRY_JOB"
    return
  fi
  local result
  result="$(sbatch --parsable \
    --job-name="${label}" \
    --time="${wall}" \
    --array="0-${last}%${throttle}" \
    --output="${log}" \
    --export=ALL,CFGDIR="${dir}" \
    experiments/gold.sbatch)"
  echo "submitted ${label}: ${result}" >&2
  echo "${result%%;*}"
}

deps=""
if [ "${DO_TRAIN}" = 1 ]; then
  cmd_job="$(submit_train s331dir10cmd "${CMD_DIR}" 71 "${THROTTLE_CMD}" 03:00:00 \
    'sec331_100k_dirichlet10_cmd_%A_%a.log')"
  hmc_job="$(submit_train s331dir10hmc "${HMC_DIR}" 17 "${THROTTLE_HMC}" 06:00:00 \
    'sec331_100k_dirichlet10_hmc_%A_%a.log')"
  deps="${cmd_job}:${hmc_job}"
fi

if [ "${DO_SCORE}" = 1 ]; then
  dep=()
  [ -n "${deps}" ] && dep=(--dependency="afterany:${deps}")
  if [ "${DRY}" = 1 ]; then
    echo "sbatch ${dep[*]-} --array=0-5 --export=ALL,RUNS_ROOT=outputs/sec331_100k_dirichlet10,COHORTS=all,EXTRA=--no-h2 experiments/evaluate_paper_metrics.sbatch" >&2
  else
    sbatch \
      --job-name=s331dir10score \
      "${dep[@]+"${dep[@]}"}" \
      --array=0-5 \
      --output='sec331_100k_dirichlet10_score_%A_%a.log' \
      --export=ALL,RUNS_ROOT=outputs/sec331_100k_dirichlet10,COHORTS=all,EXTRA=--no-h2 \
      experiments/evaluate_paper_metrics.sbatch
  fi
fi

if [ "${DRY}" = 1 ]; then
  echo "dry run complete; nothing submitted"
else
  echo "submitted; monitor with: squeue -u \"${USER}\""
fi

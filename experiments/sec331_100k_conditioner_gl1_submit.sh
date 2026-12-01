#!/usr/bin/env bash
# Submit the corrected Chapter 3 conditioner axis to DSI.
#
# The original axis-B configs fixed rank-8 low-rank covariance.  The thesis
# design fixes GL(lambda=1) for LN/LTN/PLN while varying the batch map.  A
# PLN-Tree transition covariance has no graphical-lasso form, so its matched
# reference is the supported full transition covariance.
#
# The 100 configs here are only the five non-mhattn maps.  Their mhattn
# references already exist in the output-covariance axis under
# outputs/sec331_100k, so the repaired grid is 100 new + 20 existing cells.
#
# Usage from the DSI repo root after syncing:
#   ./experiments/sec331_100k_conditioner_gl1_submit.sh
#   ./experiments/sec331_100k_conditioner_gl1_submit.sh --dry-run
#   ./experiments/sec331_100k_conditioner_gl1_submit.sh --train-only
#   ./experiments/sec331_100k_conditioner_gl1_submit.sh --score-only
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DRY=0
DO_TRAIN=1
DO_SCORE=1
LIMIT="${LIMIT:-190}"
THROTTLE_CMD="${THROTTLE_CMD:-16}"
THROTTLE_HMC="${THROTTLE_HMC:-8}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run|-n) DRY=1 ;;
    --train-only) DO_SCORE=0 ;;
    --score-only) DO_TRAIN=0 ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

CMD_DIR="configs/treevae/sec331_100k_conditioner_gl1/cmd"
HMC_DIR="configs/treevae/sec331_100k_conditioner_gl1/hmc"

count_cfgs() {
  find "$1" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' '
}

expect_count() {
  local dir="$1" expected="$2" got
  got="$(count_cfgs "${dir}")"
  if [ "${got}" != "${expected}" ]; then
    echo "FATAL: ${dir} has ${got} configs; expected ${expected}." >&2
    exit 1
  fi
}

expect_count "${CMD_DIR}" 80
expect_count "${HMC_DIR}" 20

DUPES="$(find "${CMD_DIR}" "${HMC_DIR}" -name '* *.json' 2>/dev/null | head -5)"
if [ -n "${DUPES}" ]; then
  echo "FATAL: duplicate-looking config filenames:" >&2
  echo "${DUPES}" | sed 's/^/  /' >&2
  exit 1
fi

queued() {
  squeue -h -u "${USER}" -t pending,running -r 2>/dev/null | wc -l | tr -d ' '
}

wait_for_capacity() {
  local want="$1" now
  [ "${DRY}" = "1" ] && return
  now="$(queued)"
  while [ "$((now + want))" -gt "${LIMIT}" ]; do
    echo "$(date +%H:%M:%S) queue=${now}, need=${want}, limit=${LIMIT}; waiting 120s" >&2
    sleep 120
    now="$(queued)"
  done
}

submit_train() {
  local label="$1" dir="$2" n="$3" throttle="$4" wall="$5" log="$6"
  echo "==> ${label}: ${n} cells" >&2
  if [ "${DRY}" = "1" ]; then
    echo "sbatch --array=0-$((n - 1))%${throttle} --export=ALL,CFGDIR=${dir} experiments/gold.sbatch" >&2
    echo "JOBID_DRY"
    return
  fi
  wait_for_capacity "${n}"
  local out
  out="$(sbatch --parsable \
    --job-name="${label}" \
    --time="${wall}" \
    --array="0-$((n - 1))%${throttle}" \
    --output="${log}" \
    --export=ALL,CFGDIR="${dir}" \
    experiments/gold.sbatch)"
  echo "submitted ${out}" >&2
  echo "${out%%;*}"
}

submit_score() {
  local deps="$1"
  local dep_args=()
  [ -n "${deps}" ] && dep_args=(--dependency="afterany:${deps}")
  echo "==> corrected-conditioner scoring: 8 shards" >&2
  if [ "${DRY}" = "1" ]; then
    echo "sbatch ${dep_args[*]-} --array=0-7 --export=ALL,RUNS_ROOT=outputs/sec331_100k,COHORTS=all,EXTRA=--no-h2 experiments/evaluate_paper_metrics.sbatch" >&2
    return
  fi
  wait_for_capacity 8
  sbatch \
    --job-name=s331condscore \
    "${dep_args[@]+"${dep_args[@]}"}" \
    --array=0-7 \
    --output='sec331_100k_conditioner_gl1_score_%A_%a.log' \
    --export=ALL,RUNS_ROOT=outputs/sec331_100k,COHORTS=all,EXTRA=--no-h2 \
    experiments/evaluate_paper_metrics.sbatch
}

DEPS=""
if [ "${DO_TRAIN}" = "1" ]; then
  cmd_job="$(submit_train s331condcmd "${CMD_DIR}" 80 "${THROTTLE_CMD}" 03:00:00 \
    'sec331_100k_conditioner_gl1_cmd_%A_%a.log')"
  hmc_job="$(submit_train s331condhmc "${HMC_DIR}" 20 "${THROTTLE_HMC}" 06:00:00 \
    'sec331_100k_conditioner_gl1_hmc_%A_%a.log')"
  DEPS="${cmd_job}:${hmc_job}"
fi

if [ "${DO_SCORE}" = "1" ]; then
  submit_score "${DEPS}"
fi

if [ "${DRY}" = "1" ]; then
  echo "dry run complete; nothing submitted"
else
  echo "submitted; monitor with: squeue -u \"${USER}\""
fi

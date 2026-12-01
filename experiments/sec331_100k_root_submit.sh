#!/usr/bin/env bash
# Submit Chapter 3's corrected root-count experiments to DSI.
#
# This is intentionally separate from sec331_pln_submit.sh: that older script
# also submits the superseded PLN re-sweep and temperature rescoring. Here the
# only work is:
#   1. DM/DTM/LN/LTN absolute-depth grid (180 cells), and
#   2. PLN/PLN-Tree per-row rarefaction grid (40 cells),
# followed by one scoring array for each output root.
#
# Usage from ~/microbiome on a DSI login node:
#   ./experiments/sec331_100k_root_submit.sh
#   ./experiments/sec331_100k_root_submit.sh --dry-run
#   ./experiments/sec331_100k_root_submit.sh --train-only
#   ./experiments/sec331_100k_root_submit.sh --score-only
#
# The script waits before each submission until the expanded SLURM task count
# fits below LIMIT (default 190). Run it inside tmux if the queue is already
# busy. THROTTLE_CMD and THROTTLE_HMC default to 16 and 8.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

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

ROOT_CMD="configs/treevae/sec331_100k_rootdepth/cmd"
ROOT_HMC="configs/treevae/sec331_100k_rootdepth/hmc"
RAREF_CMD="configs/treevae/sec331_100k_raref/cmd"
RAREF_HMC="configs/treevae/sec331_100k_raref/hmc"

count_cfgs() {
  find "$1" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' '
}

expect_count() {
  local dir="$1" expected="$2" got
  got="$(count_cfgs "${dir}")"
  if [ "${got}" != "${expected}" ]; then
    echo "FATAL: ${dir} has ${got} configs; expected ${expected}." >&2
    echo "Regenerate locally and sync again before submitting." >&2
    exit 1
  fi
}

expect_count "${ROOT_CMD}" 144
expect_count "${ROOT_HMC}" 36
expect_count "${RAREF_CMD}" 32
expect_count "${RAREF_HMC}" 8

DUPES="$(find "${ROOT_CMD}" "${ROOT_HMC}" "${RAREF_CMD}" "${RAREF_HMC}" \
  -name '* *.json' 2>/dev/null | head -5)"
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
  local label="$1" runs="$2" shards="$3" deps="$4" log="$5"
  local dep_args=()
  [ -n "${deps}" ] && dep_args=(--dependency="afterany:${deps}")
  echo "==> ${label}: ${shards} scoring shards" >&2
  if [ "${DRY}" = "1" ]; then
    echo "sbatch ${dep_args[*]-} --array=0-$((shards - 1)) --export=ALL,RUNS_ROOT=${runs},COHORTS=all,EXTRA=--overwrite experiments/evaluate_paper_metrics.sbatch" >&2
    return
  fi
  wait_for_capacity "${shards}"
  sbatch \
    --job-name="${label}" \
    "${dep_args[@]+"${dep_args[@]}"}" \
    --array="0-$((shards - 1))" \
    --output="${log}" \
    --export=ALL,RUNS_ROOT="${runs}",COHORTS=all,EXTRA=--overwrite \
    experiments/evaluate_paper_metrics.sbatch
}

ROOT_DEPS=""
RAREF_DEPS=""
if [ "${DO_TRAIN}" = "1" ]; then
  j="$(submit_train s331rootcmd "${ROOT_CMD}" 144 "${THROTTLE_CMD}" 03:00:00 'sec331_100k_rootdepth_cmd_%A_%a.log')"
  ROOT_DEPS="${j}"
  j="$(submit_train s331roothmc "${ROOT_HMC}" 36 "${THROTTLE_HMC}" 06:00:00 'sec331_100k_rootdepth_hmc_%A_%a.log')"
  ROOT_DEPS="${ROOT_DEPS}:${j}"
  j="$(submit_train s331rarefcmd "${RAREF_CMD}" 32 "${THROTTLE_CMD}" 03:00:00 'sec331_100k_raref_cmd_%A_%a.log')"
  RAREF_DEPS="${j}"
  j="$(submit_train s331rarefhmc "${RAREF_HMC}" 8 "${THROTTLE_HMC}" 06:00:00 'sec331_100k_raref_hmc_%A_%a.log')"
  RAREF_DEPS="${RAREF_DEPS}:${j}"
fi

if [ "${DO_SCORE}" = "1" ]; then
  submit_score s331rootscore outputs/sec331_100k_rootdepth 8 "${ROOT_DEPS}" \
    'sec331_100k_rootdepth_score_%A_%a.log'
  submit_score s331rarefscore outputs/sec331_100k_raref 4 "${RAREF_DEPS}" \
    'sec331_100k_raref_score_%A_%a.log'
fi

if [ "${DRY}" = "1" ]; then
  echo "dry run complete; nothing submitted"
else
  echo "submitted; monitor with: squeue -u \"${USER}\""
fi

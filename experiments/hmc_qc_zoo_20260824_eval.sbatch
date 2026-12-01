#!/usr/bin/env bash
#SBATCH --job-name=hmc_qc_zoo_eval
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-16
#SBATCH --output=hmc_qc_zoo_eval_%A_%a.log
#
# Prior-only evaluation of the 188-run HMC-QC zoo. Tasks 0-11 stripe the 156
# N=100,000/seed=42 runs; tasks 12-16 each own one remaining data signature.
# Thus every task builds the large HMC bundle exactly once and no cached bundle
# can be reused across a different multinomial total or random seed.
# Submit only after every training task has produced best_model.pt:
#   sbatch experiments/hmc_qc_zoo_20260824_eval.sbatch
set -euo pipefail

ROOT="${REPO:-${SLURM_SUBMIT_DIR:-}}"
if [ -z "${ROOT}" ] || [ ! -f "${ROOT}/experiments/hmc_qc_eval.sbatch" ]; then
  echo "FATAL: submit from the repository root (cd ~/microbiome), or export REPO." >&2
  exit 1
fi
cd "${ROOT}"

N=$(find outputs/gold/hmc_qc -maxdepth 2 -path \
    '*/hmc_qc_zoo_20260824_*/best_model.pt' 2>/dev/null | wc -l | tr -d ' ')
if [ "${N}" -ne 188 ]; then
  echo "FATAL: expected 188 trained HMC-QC zoo checkpoints, found ${N}." >&2
  exit 1
fi

export REPO="${ROOT}"
IDX=${SLURM_ARRAY_TASK_ID:-0}
if (( IDX < 12 )); then
  export NAME_REGEX='^hmc_qc_zoo_20260824_(?!depth_|seed_)'
  export SHARD_SPEC="${IDX}/12"
  export SCOREBOARD_TAG="hmc_qc_zoo_20260824_base_shard${IDX}of12"
  export NO_SHARD=0
else
  export NO_SHARD=1
  case "${IDX}" in
    12) export NAME_REGEX='^hmc_qc_zoo_20260824_depth_.*_n500_xattn1_'; export SCOREBOARD_TAG='hmc_qc_zoo_20260824_n500' ;;
    13) export NAME_REGEX='^hmc_qc_zoo_20260824_depth_.*_n5000_xattn1_'; export SCOREBOARD_TAG='hmc_qc_zoo_20260824_n5000' ;;
    14) export NAME_REGEX='^hmc_qc_zoo_20260824_depth_.*_n20000_xattn1_'; export SCOREBOARD_TAG='hmc_qc_zoo_20260824_n20000' ;;
    15) export NAME_REGEX='^hmc_qc_zoo_20260824_seed_.*_seed7_n100000_'; export SCOREBOARD_TAG='hmc_qc_zoo_20260824_seed7' ;;
    16) export NAME_REGEX='^hmc_qc_zoo_20260824_seed_.*_seed2026_n100000_'; export SCOREBOARD_TAG='hmc_qc_zoo_20260824_seed2026' ;;
    *) echo "FATAL: evaluation task ${IDX} out of range." >&2; exit 1 ;;
  esac
fi
exec bash experiments/hmc_qc_eval.sbatch

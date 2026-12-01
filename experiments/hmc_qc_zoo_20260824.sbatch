#!/usr/bin/env bash
#SBATCH --job-name=hmc_qc_zoo
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-187%16
#SBATCH --output=hmc_qc_zoo_%A_%a.log
#
# Dedicated immutable HMC-QC-only wrapper. Submit FROM ~/microbiome after:
#   bash experiments/preflight_hmc_qc_zoo.sh
#
# This wrapper sets a runtime cohort lock and delegates the actual interpreter
# discovery/config routing to gold.sbatch. It never targets hmc_denovo; the
# similarly named hmc_denovo_tree.nwk is only the broad tree ASSET and is pruned
# to the exact HMC-QC taxa by the loader.
set -euo pipefail

ROOT="${REPO:-${SLURM_SUBMIT_DIR:-}}"
if [ -z "${ROOT}" ] || [ ! -f "${ROOT}/experiments/gold.sbatch" ]; then
  echo "FATAL: submit from the repository root (cd ~/microbiome), or export REPO." >&2
  exit 1
fi
cd "${ROOT}"

export CFGDIR="configs/treevae/sweep_hmc_qc_zoo_20260824"
export REQUIRE_COHORT="hmc_qc"
exec bash experiments/gold.sbatch

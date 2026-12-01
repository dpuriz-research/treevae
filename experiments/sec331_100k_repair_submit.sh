#!/usr/bin/env bash
# Finish the seven latent cells that were missed because the submitted array
# indices resolved against a different DSI config catalog/order, then score
# them. Also rescore the already-complete 80-cell PLN/PLN-Tree root-depth grid.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "${ROOT}"

command -v sbatch >/dev/null 2>&1 || {
  echo "FATAL: sbatch is unavailable; run this script on DSI." >&2
  exit 1
}

LATENT_SRC="configs/treevae/sec331_100k_latent"
REPAIR_ROOT="configs/treevae/sec331_100k_latent_repair"
CMD_REPAIR="${REPAIR_ROOT}/cmd"
HMC_REPAIR="${REPAIR_ROOT}/hmc"

cmd_names=(
  combined4_plntree_amortmlp
  combined4_plntree_amortuz
  healthy_nonnewborn_plntree_amortmlp
  healthy_nonnewborn_plntree_amortuz
)
hmc_names=(
  hmc_qc_pln_ugauss
  hmc_qc_pln_umog10
  hmc_qc_plntree_vamp
)

# Build immutable, tiny config sets so tasks 0..3 and 0..2 cannot be redirected
# by catalog drift, collation, or unrelated files in the 252-config directory.
mkdir -p "${CMD_REPAIR}" "${HMC_REPAIR}"
find "${CMD_REPAIR}" "${HMC_REPAIR}" -maxdepth 1 -type f -name '*.json' -delete
for name in "${cmd_names[@]}"; do
  src="${LATENT_SRC}/cmd/${name}.json"
  [ -f "${src}" ] || { echo "FATAL: missing ${src}" >&2; exit 1; }
  cp "${src}" "${CMD_REPAIR}/"
done
for name in "${hmc_names[@]}"; do
  src="${LATENT_SRC}/hmc/${name}.json"
  [ -f "${src}" ] || { echo "FATAL: missing ${src}" >&2; exit 1; }
  cp "${src}" "${HMC_REPAIR}/"
done

# Submit through the cohort wrappers so their measured 3h/6h time limits apply;
# direct gold.sbatch submission would impose its generic 2h limit, which is too
# short for the HMC PLN prior cells.
CMD_JOB=$(sbatch --parsable --array=0-3%4 \
  --export=ALL,CFGDIR="${CMD_REPAIR}" experiments/sec331_100k_latent_cmd.sbatch)
HMC_JOB=$(sbatch --parsable --array=0-2%3 \
  --export=ALL,CFGDIR="${HMC_REPAIR}" experiments/sec331_100k_latent_hmc.sbatch)
LATENT_SCORE_JOB=$(sbatch --parsable \
  --dependency="afterany:${CMD_JOB}:${HMC_JOB}" \
  --export=ALL,EXTRA=--no-h2 experiments/sec331_100k_latent_score.sbatch)

# The 80 root-depth checkpoints already exist. The scorer's new preflight makes
# this fail rather than score a partial grid if that is no longer true.
ROOT_SCORE_JOB=$(sbatch --parsable experiments/sec331_100k_rootdepth_pln_score.sbatch)

printf 'latent cMD repair: %s\n' "${CMD_JOB}"
printf 'latent HMC repair: %s\n' "${HMC_JOB}"
printf 'latent scoring:    %s\n' "${LATENT_SCORE_JOB}"
printf 'root-depth score:  %s\n' "${ROOT_SCORE_JOB}"
printf 'monitor: squeue -u %q -o %q\n' "${USER}" '%.18i %.30j %.2t %.10M %R'

#!/usr/bin/env bash
#SBATCH --job-name=sec331pre
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=sec331_preflight_%j.log
#
# Preflight the section-3.3.1 sweep as a JOB rather than on the login node:
# it builds all 290 models, runs one training step and one generate for each,
# and loads four real cMD cohorts to do it -- too heavy for a shared login
# node, and it needs torch anyway.
#
#   cd ~/microbiome && sbatch experiments/sec331_preflight.sbatch
#
# CFGDIR targets a different config root (default configs/treevae/sec331), for
# a re-sweep that lives in its own directory:
#   CFGDIR=configs/treevae/sec331_pln sbatch experiments/sec331_preflight.sbatch
#
# Exits non-zero if ANY config fails to build/train/generate or fails the
# likelihood-identity audit, so check the exit state before submitting the
# training arrays:
#   sacct -j <jobid> --format=JobID,State,ExitCode
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/preflight_sec331.py" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root. Submit from it:" >&2
  echo "  cd ~/microbiome && sbatch experiments/sec331_preflight.sbatch" >&2
  exit 1
fi
# SLURM redirects stdout to a FILE, so Python block-buffers it (~8 KB) and a
# job that is working normally can show an almost-empty log for minutes. That
# is indistinguishable from a hang while you are watching it. Unbuffer.
export PYTHONUNBUFFERED=1

cd "${ROOT}"

CFGDIR="${CFGDIR:-configs/treevae/sec331}"
if [ ! -d "${ROOT}/${CFGDIR}" ]; then
  echo "FATAL: CFGDIR '${CFGDIR}' does not exist under ${ROOT}." >&2
  echo "       Did you run ./sync_to_dsi.sh after generating the configs?" >&2
  exit 1
fi
N_CFG=$(find "${ROOT}/${CFGDIR}" -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
if [ "${N_CFG}" = "0" ]; then
  echo "FATAL: no *.json under ${CFGDIR} -- nothing to preflight." >&2
  exit 1
fi

echo "preflight   host $(hostname)   $(date "+%Y-%m-%dT%H:%M:%S")   repo ${ROOT}"
echo "config dir  ${CFGDIR}   (${N_CFG} configs)"
exec bash "${ROOT}/experiments/py.sh" "${ROOT}/experiments/preflight_sec331.py" \
     --config-dir "${ROOT}/${CFGDIR}"

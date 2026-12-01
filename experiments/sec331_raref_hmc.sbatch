#!/usr/bin/env bash
#SBATCH --job-name=rarefhmc
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 6h: measured 0.2 s/epoch at N=1,162 on this same hidden=256/n_layers=4
# architecture, so ~19 s/epoch at N=109,443 -> 150 epochs is ~50 min, plus the
# 5-10 min two-pass scan of HMC's 168k x 4,680 table. ~4x headroom for a slower
# cluster core, without reaching for the 12h cap (see gold.sbatch on why the
# cap is the wrong request). %8 not %16: each task holds the full HMC table.
#SBATCH --time=06:00:00
#SBATCH --array=0-7%8
#SBATCH --output=sec331_raref_hmc_%A_%a.log
#
# PER-ROW RAREFACTION stage, the depth axis PLN and PLN-Tree can take.
# 8 configs under configs/treevae/sec331_raref/hmc: 2 families x 4 rungs
# (frac = 1.0 / 0.1 / 0.01 / 0.001) x hmc_qc.
#
# WHY THIS IS A SEPARATE STAGE FROM sec331_rootdepth. That sweep's fixed
# rungs make N a point mass, which gen_sec331_configs.cell() REFUSES for
# pln/pln_tree: those two model N, so fitting a Poisson to a constant costs
# ~0.5*log(2*pi*n) nats/row even at the optimum and the ladder measures the
# arm. Scaling each row's OWN depth instead moves the depth distribution
# down while preserving its shape (measured on combined4: CV 0.408 at every
# rung), so N stays over-dispersed and the Poisson root has something real
# to fit. frac=1.0 is the in-sweep control and equals the main-matrix
# real-depth cell.
#
# Section 3.3.1 (Likelihoods), HMC cohort: 57 configs under
# configs/treevae/sec331/hmc -- six likelihood families plus the Poisson-start
# ablation, swept over the output covariance and the batch-effect decoder.
#
# Submit FROM THE REPO ROOT:
#   cd ~/microbiome && sbatch experiments/sec331_raref_hmc.sbatch
#
# This is a thin wrapper: it sets CFGDIR and hands off to gold.sbatch, which
# carries the repo-root discovery, the per-node python search (the DSI node
# images differ -- see its comments), the empty-config-dir hard error and the
# model -> entrypoint routing. Nothing is duplicated here except the header,
# because only #SBATCH lines in the submitted file are read by sbatch.
set -euo pipefail

# sbatch runs a spooled COPY of this file, so $0 is /var/spool/slurmd/... and
# cannot locate the repo. SLURM_SUBMIT_DIR is the directory sbatch was invoked
# from, which per the header instructions is the repo root.
for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/gold.sbatch" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root. Submit from it:" >&2
  echo "  cd ~/microbiome && sbatch experiments/sec331_raref_hmc.sbatch" >&2
  echo "or pass it: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi

# SLURM redirects stdout to a FILE, so Python block-buffers it (~8 KB) and a
# job that is working normally can show an almost-empty log for minutes. That
# is indistinguishable from a hang while you are watching it. Unbuffer.
export PYTHONUNBUFFERED=1

export CFGDIR="${CFGDIR:-configs/treevae/sec331_raref/hmc}"

# An --array narrower than the config set skips the tail. This is a WARNING,
# not an error, because narrowing it deliberately is the normal workflow here:
# SLURM counts every PENDING array task against MaxSubmitJobPerUser, so a
# 232-task array is 232 submitted jobs the instant it lands and gets rejected
# outright by a QOS limit. experiments/submit_chunked.sh exists to split it,
# and a hard failure here would break exactly that. Printed once, by the array's
# lowest task, so a chunked submission does not emit it 100 times.
#
# The RELIABLE coverage check is after the fact and reads disk, not indices:
#   ./experiments/sec331_status.sh --missing
N_CFG=$(find "${ROOT}/${CFGDIR}" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
if [ -n "${SLURM_ARRAY_TASK_COUNT:-}" ] \
   && [ "${SLURM_ARRAY_TASK_ID:-0}" = "${SLURM_ARRAY_TASK_MIN:-0}" ] \
   && [ "${N_CFG}" -gt "${SLURM_ARRAY_TASK_COUNT}" ]; then
  echo "NOTE: ${N_CFG} configs in ${CFGDIR}, this array covers ${SLURM_ARRAY_TASK_COUNT}"
  echo "      (indices ${SLURM_ARRAY_TASK_MIN:-?}-${SLURM_ARRAY_TASK_MAX:-?}). Fine if you are"
  echo "      chunking; verify with ./experiments/sec331_status.sh --missing when done."
fi

exec bash "${ROOT}/experiments/gold.sbatch"

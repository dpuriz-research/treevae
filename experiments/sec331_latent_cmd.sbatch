#!/usr/bin/env bash
#SBATCH --job-name=latentcmd
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 3h: same architectures and cohorts as sec331_cmd.sbatch, which measured the
# heaviest cMD cell at ~17 min including the tree/parquet load. The fitted-prior
# and amortized-RE arms add <2% parameters, so the envelope is unchanged.
#SBATCH --time=03:00:00
#SBATCH --array=0-143%16
#SBATCH --output=sec331_latent_cmd_%A_%a.log
#
# Thesis sections 3.3.2 (Loss Function), 3.3.3 (Choice of Prior) and 3.3.4
# (Random Effect Amortization), cMD cohorts: 144 configs under
# configs/treevae/sec331_latent/cmd -- 12 arms x 6 likelihood families x the
# two cMD cohorts (combined4, healthy_nonnewborn). Each arm is ONE factor off
# that family's promoted section-3.3.1 cell, with an in-sweep 'base' control.
#
# Submit FROM THE REPO ROOT:
#   cd ~/microbiome && sbatch experiments/sec331_latent_cmd.sbatch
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
  echo "  cd ~/microbiome && sbatch experiments/sec331_latent_cmd.sbatch" >&2
  echo "or pass it: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi

# SLURM redirects stdout to a FILE, so Python block-buffers it (~8 KB) and a
# job that is working normally can show an almost-empty log for minutes. That
# is indistinguishable from a hang while you are watching it. Unbuffer.
export PYTHONUNBUFFERED=1

export CFGDIR="${CFGDIR:-configs/treevae/sec331_latent/cmd}"

# An --array narrower than the config set skips the tail. WARNING, not an error:
# SLURM counts every PENDING array task against MaxSubmitJobPerUser, so chunking
# with experiments/submit_chunked.sh is the normal workflow and a hard failure
# here would break it. Printed once, by the array's lowest task.
N_CFG=$(find "${ROOT}/${CFGDIR}" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
if [ -n "${SLURM_ARRAY_TASK_COUNT:-}" ] \
   && [ "${SLURM_ARRAY_TASK_ID:-0}" = "${SLURM_ARRAY_TASK_MIN:-0}" ] \
   && [ "${N_CFG}" -gt "${SLURM_ARRAY_TASK_COUNT}" ]; then
  echo "NOTE: ${N_CFG} configs in ${CFGDIR}, this array covers ${SLURM_ARRAY_TASK_COUNT}"
  echo "      (indices ${SLURM_ARRAY_TASK_MIN:-?}-${SLURM_ARRAY_TASK_MAX:-?}). Fine if you are"
  echo "      chunking; verify against disk when done."
fi

exec bash "${ROOT}/experiments/gold.sbatch"

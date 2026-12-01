#!/usr/bin/env bash
#SBATCH --job-name=udircmd
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 3h: same architectures and cohorts as sec331_cmd.sbatch, which measured the
# heaviest cMD cell at ~17 min including the tree/parquet load. The fitted-prior
# and amortized-RE arms add <2% parameters, so the envelope is unchanged.
#SBATCH --time=03:00:00
#SBATCH --array=0-23%16
#SBATCH --output=sec331_udir_cmd_%A_%a.log
#
# Thesis section 3.3.3 (Choice of Prior), DIRICHLET LATENT arms, cMD cohorts: 24 configs under
# configs/treevae/sec331_udir/cmd -- 2 arms x 6 likelihood families x the two cMD cohorts (combined4, healthy_nonnewborn).
#
# udir1      p(u) = Dir(1,...,1), uniform on the simplex (the isotropic
#            reference for this axis, the analogue of N(0, I))
# udirlearn  p(u) = Dir(alpha_0) with alpha_0 fitted
#
# Both replace the LATENT, not just its density: q(u|x,s) = Dir(alpha(x,s))
# with an analytic Dirichlet-Dirichlet KL, so u lives on the simplex. The
# base/ugauss/umog10/vamp arms of sec331_latent are the Gaussian-latent
# comparison and are NOT re-run here.
#
# Submit FROM THE REPO ROOT:
#   cd ~/microbiome && sbatch experiments/sec331_udir_cmd.sbatch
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
  echo "  cd ~/microbiome && sbatch experiments/sec331_udir_cmd.sbatch" >&2
  echo "or pass it: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi

# SLURM redirects stdout to a FILE, so Python block-buffers it (~8 KB) and a
# job that is working normally can show an almost-empty log for minutes. That
# is indistinguishable from a hang while you are watching it. Unbuffer.
export PYTHONUNBUFFERED=1

export CFGDIR="${CFGDIR:-configs/treevae/sec331_udir/cmd}"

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

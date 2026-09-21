#!/usr/bin/env bash
#SBATCH --job-name=hetercmd
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 3h: as sec331_cmd.sbatch. HeteroLowRankCov decodes L(z) per sample, which is
# one extra decoder head, not a change of order.
#SBATCH --time=03:00:00
#SBATCH --array=0-11%12
#SBATCH --output=sec331_hetero_cmd_%A_%a.log
#
# The Sigma(z) (heteroscedastic residual) arm, cMD cohorts: 12 configs under
# configs/treevae/sec331_hetero/cmd -- section 3.3.1's own axis-A cells with
# psi_hetero / logit_hetero turned on, so each reads DIRECTLY against an axis-A
# number already on disk. Supersedes sweep_sigz, whose 134 trained runs all had
# max|L| == 0.0 exactly (zero-init is a fixed point of the Woodbury KL; fixed
# 2026-08-23).
#
# Submit FROM THE REPO ROOT:
#   cd ~/microbiome && sbatch experiments/sec331_hetero_cmd.sbatch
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
  echo "  cd ~/microbiome && sbatch experiments/sec331_hetero_cmd.sbatch" >&2
  echo "or pass it: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi

# SLURM redirects stdout to a FILE, so Python block-buffers it (~8 KB) and a
# job that is working normally can show an almost-empty log for minutes. That
# is indistinguishable from a hang while you are watching it. Unbuffer.
export PYTHONUNBUFFERED=1

export CFGDIR="${CFGDIR:-configs/treevae/sec331_hetero/cmd}"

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

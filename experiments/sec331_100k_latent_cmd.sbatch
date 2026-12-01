#!/usr/bin/env bash
#SBATCH --job-name=100k_latcmd
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 3h: the heaviest cMD cell (disease_nonnewborn, N=10,060, PLN-Tree with a full
# node covariance, 294k params) measured 1.4 s/epoch, so the new 600-epoch cap
# plus the ~3 min tree/parquet load is ~17 min. Most cells stop earlier through
# patience=60. Sized to the work, NOT to the 12h
# partition cap -- see gold.sbatch's own note on why requesting the max makes a
# job unschedulable ahead of a maintenance reservation.
#SBATCH --time=03:00:00
#SBATCH --array=0-167%16
#SBATCH --output=sec331_100k_latent_cmd_%A_%a.log
#
# FIXED-DEPTH RE-RUN: loss / prior / amortization, incl. the Dirichlet-latent arms, CMD (168 configs under
# configs/treevae/sec331_100k_latent/cmd).
#
# Every row is resampled to a FLAT 100,000 reads from its relative
# abundances, for every cohort and every likelihood. That is a heavy
# DOWNsample for cMD (real medians 29-43M) and an UPsample for HMC (real
# median 35.8k over the retained genera), so HMC rows are being given ~3x
# more reads than were sequenced, which the likelihood then treats as
# observed. Read HMC accordingly.
#
# N is therefore CONDITIONED on and constant. poisson_depth is off (a
# Poisson root cannot fit a point mass) and the ln_pois/ltn_pois cells are
# skipped for the same reason. PLN and PLN-Tree are included only via
# --allow-fixed-depth-pln: they MODEL N, so at a constant N they pay a
# fixed ~6.4 nats/row penalty no parameter can remove. That handicap is
# real and belongs in any table that compares them with the other four.
#
# Varying N is the root-count ABLATION (configs/treevae/sec331_rootdepth,
# 180 cells over 9 arms) and the rarefaction stage for the PLN class.
#
# Writes to its own run root; the real-depth runs the current tables cite
# are untouched.
#
# Section 3.3.1 (Likelihoods), cMD cohorts: 228 configs under
# configs/treevae/sec331/cmd -- six likelihood families x four cMD cohorts,
# swept over the output covariance and the batch-effect decoder.
#
# Submit FROM THE REPO ROOT:
#   cd ~/microbiome && sbatch experiments/sec331_100k_latent_cmd.sbatch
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
  echo "  cd ~/microbiome && sbatch experiments/sec331_100k_latent_cmd.sbatch" >&2
  echo "or pass it: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi

# SLURM redirects stdout to a FILE, so Python block-buffers it (~8 KB) and a
# job that is working normally can show an almost-empty log for minutes. That
# is indistinguishable from a hang while you are watching it. Unbuffer.
export PYTHONUNBUFFERED=1

export CFGDIR="${CFGDIR:-configs/treevae/sec331_100k_latent/cmd}"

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

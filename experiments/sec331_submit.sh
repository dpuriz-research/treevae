#!/usr/bin/env bash
# Submit the whole section-3.3.1 (Likelihoods) pipeline to DSI in one go:
#
#   1. cMD training array    configs/treevae/sec331/cmd   (176 tasks)
#   2. HMC training array    configs/treevae/sec331/hmc   ( 44 tasks)
#   3. scoring array         evaluate_paper_metrics.py over outputs/sec331,
#                            held until BOTH training arrays finish
#
# Both training arrays reuse experiments/gold.sbatch unchanged -- it already
# takes the config directory through CFGDIR and re-globs per task, and it
# carries the node-image python discovery that every DSI array needs. Only the
# walltime, job name and log pattern are overridden here, because the two
# cohorts groups are very different sizes: cMD is 1.3k-10k samples per cohort,
# HMC is ~100k at hidden=256/n_layers=4.
#
# WALLTIMES are sized to MEASURED work, not to the 12h partition cap: SLURM
# refuses to start a job that cannot finish before a maintenance reservation
# opens, so an over-long request goes unschedulable well ahead of the window
# (see gold.sbatch's own note).
#   cMD 3h  -- the heaviest cMD cell (disease_nonnewborn, N=10,060, PLN-Tree
#              with a full node covariance, 294k params) measured 1.4 s/epoch,
#              so the 600-epoch cap + the ~3 min tree/parquet load is ~17 min.
#              Most cells stop earlier through patience=60. 3h is ~10x the cap
#              estimate and still above the 102.8 min worst case this repo
#              has ever recorded for a VAE-family task.
#   HMC 6h  -- measured 0.2 s/epoch at N=1,162 on the same hidden=256/
#              n_layers=4 architecture; linear in N that is ~19 s/epoch at
#              N=109,443, so 150 epochs is ~50 min plus a ~5-10 min two-pass
#              load. 6h leaves ~4x headroom for a slower cluster core without
#              reaching for the cap.
#
# Usage, from the repo root on the LOGIN node after ./sync_to_dsi.sh:
#   ./experiments/sec331_submit.sh              # submit everything
#   ./experiments/sec331_submit.sh --dry-run    # print the sbatch lines only
#   ./experiments/sec331_submit.sh --no-hmc     # cMD cohorts only
#   ./experiments/sec331_submit.sh --train-only # skip the scoring array
#
# Pull results back with:
#   ./sync_from_dsi.sh --root outputs/sec331 --slim   (--root is REQUIRED:
#                                  the default only pulls outputs/gold)
# then rank and promote:
#   python experiments/sec331_scoreboard.py --promote
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

DRY=0; DO_HMC=1; DO_EVAL=1; CONCURRENCY="${CONCURRENCY:-16}"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run|-n) DRY=1 ;;
    --no-hmc)     DO_HMC=0 ;;
    --train-only) DO_EVAL=0 ;;
    -h|--help)    sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "sec331_submit: unknown option '$1' (try --help)" >&2; exit 2 ;;
  esac
  shift
done

count_cfgs() { find "$1" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' '; }

CMD_DIR="configs/treevae/sec331/cmd"
HMC_DIR="configs/treevae/sec331/hmc"
N_CMD=$(count_cfgs "${CMD_DIR}")
N_HMC=$(count_cfgs "${HMC_DIR}")

# An empty config directory is the failure mode gold.sbatch calls out by name:
# every task takes the "nothing to do" branch and the array reports COMPLETED in
# seconds having trained nothing. Refuse to submit rather than discover it later.
if [ "${N_CMD}" = "0" ]; then
  echo "FATAL: no configs in ${CMD_DIR}." >&2
  echo "       Generate them first: python experiments/gen_sec331_configs.py" >&2
  echo "       (and re-run ./sync_to_dsi.sh if you generated them locally)." >&2
  exit 1
fi
if [ "${DO_HMC}" = "1" ] && [ "${N_HMC}" = "0" ]; then
  echo "FATAL: --no-hmc not given but ${HMC_DIR} is empty." >&2
  exit 1
fi

# A duplicate config ("<name> 2.json", the shape every file-sync client leaves
# behind) is not a harmless extra task: it carries the ORIGINAL out_dir, so two
# array tasks train different models into the same directory and the last one
# to finish wins, with nothing in the logs to say so. Refuse to submit.
DUPES=$(find "${CMD_DIR}" "${HMC_DIR}" -name '* *.json' 2>/dev/null | head -5)
if [ -n "${DUPES}" ]; then
  echo "FATAL: config filenames with spaces (sync-client duplicates?):" >&2
  echo "${DUPES}" | sed 's/^/  /' >&2
  echo "       Regenerate: rm -rf configs/treevae/sec331 && \\" >&2
  echo "                   python experiments/gen_sec331_configs.py" >&2
  exit 1
fi

echo "section 3.3.1 sweep: ${N_CMD} cMD configs, ${N_HMC} HMC configs"
echo

# Progress goes to STDERR and only the job id to STDOUT, because the callers
# capture stdout ($(submit ... | tail -1)) to chain --dependency -- with the
# banner on stdout the user would see nothing and the job id would be polluted.
submit() {   # submit <description> <sbatch args...>
  local desc="$1"; shift
  echo "==> ${desc}" >&2
  { printf '    sbatch'; printf ' %q' "$@"; printf '\n'; } >&2
  if [ "${DRY}" = "1" ]; then echo "JOBID_DRY"; return 0; fi
  local out; out="$(sbatch "$@")"
  echo "    ${out}" >&2
  echo "${out}" | awk '{print $NF}'
}

CMD_JOB=$(submit "cMD training array (${N_CMD} tasks, 3h each)" \
  --job-name=sec331cmd \
  --time=03:00:00 \
  --array="0-$((N_CMD - 1))%${CONCURRENCY}" \
  --output=sec331_cmd_%A_%a.log \
  --export=ALL,CFGDIR="${CMD_DIR}" \
  experiments/gold.sbatch | tail -1)

DEPS="afterany:${CMD_JOB}"
if [ "${DO_HMC}" = "1" ]; then
  HMC_JOB=$(submit "HMC training array (${N_HMC} tasks, 6h each)" \
    --job-name=sec331hmc \
    --time=06:00:00 \
    --array="0-$((N_HMC - 1))%8" \
    --output=sec331_hmc_%A_%a.log \
    --export=ALL,CFGDIR="${HMC_DIR}" \
    experiments/gold.sbatch | tail -1)
  DEPS="${DEPS}:${HMC_JOB}"
fi

if [ "${DO_EVAL}" = "1" ]; then
  # afterany, not afterok: a single failed cell must not block scoring the 219
  # that succeeded. The scorer skips run dirs with no best_model.pt on its own.
  # 8 shards, contiguous, so each shard covers whole cohorts and builds each
  # bundle once (see evaluate_paper_metrics.py's --shard).
  submit "scoring array (8 shards, held on ${DEPS})" \
    --job-name=sec331score \
    --dependency="${DEPS}" \
    --array=0-7 \
    --export=ALL,RUNS_ROOT=outputs/sec331,COHORTS=all,NSHARD=8,EXTRA=--overwrite \
    experiments/evaluate_paper_metrics.sbatch >/dev/null
fi

echo
if [ "${DRY}" = "1" ]; then
  echo "(dry run — nothing submitted)"
else
  echo "submitted. watch with:  squeue -u \$USER"
  echo "then, once everything is COMPLETED:"
  echo "  ./sync_from_dsi.sh --root outputs/sec331 --slim"
  echo "  python experiments/sec331_scoreboard.py --promote"
fi

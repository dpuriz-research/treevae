#!/usr/bin/env bash
#SBATCH --job-name=holdscore
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 8h: inference only. ~4,250 runs over 64 cost-balanced shards; a full-cohort
# hmc_qc paper score was 2-4 min, and the test-only one reads 30% of the rows.
#SBATCH --time=08:00:00
#SBATCH --array=0-63
#SBATCH --output=holdout_score_%A_%a.log
#
# TEST-SET scoring of the held-out replicates (experiments/holdout_runs.tsv):
# evaluate_paper_metrics.py, evaluate_cov_frobenius.py and evaluate_mmd.py, all
# with --require-holdout, so every score is computed on the run's own test rows
# and a run without a split is refused. A batch is scored with >= 15 test rows
# (MIN_BATCH_N): every study has >= 50 rows, so 30% keeps every study in.
#
# Normally submitted by experiments/holdout_submit.sh score. Environment:
#   MODE        score (default) | collect | aggregate
#   TAGS        manifest tags to score (default: every non-temperature tag)
#   TAIL_TEMP   tail temperature, with TAIL_CUTOFF (default 1.0 = off); a
#               temp_* TAGS value must name the same setting
#   EXTRA       extra flags for all three scorers, e.g. --overwrite
# Shard count = array size, so a narrower --array cannot drop runs.
#
# Writes <run>/metrics_{paper,cov,mmd}_test[_T<t>_c<c>].json per run, shard
# scoreboards under outputs/holdout/_scores/, and (MODE=aggregate) the
# five-seed means under outputs/holdout/_mean/. Pull back with
#   ./sync_from_dsi.sh --root outputs/holdout --scores-only
set -uo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/holdout_aggregate.py" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root; submit from ~/microbiome." >&2
  exit 1
fi
cd "${ROOT}"
export PYTHONUNBUFFERED=1

MANIFEST="${MANIFEST:-experiments/holdout_runs.tsv}"
# OUTDIR / MEAN_ROOT / AGG_DIR default to the held-out sweep; another sweep
# (e.g. the cMD depth re-run) points them at its own root.
OUTDIR="${OUTDIR:-outputs/holdout/_scores}"
MEAN_ROOT="${MEAN_ROOT:-outputs/holdout/_mean}"
AGG_DIR="${AGG_DIR:-outputs/holdout/_aggregate}"
MIN_BATCH_N="${MIN_BATCH_N:-15}"
TAIL_TEMP="${TAIL_TEMP:-1.0}"
TAIL_CUTOFF="${TAIL_CUTOFF:-0.001}"
COMMON=(--manifest "${MANIFEST}" --require-holdout --min-batch-n "${MIN_BATCH_N}"
        --tail-temp "${TAIL_TEMP}" --tail-cutoff "${TAIL_CUTOFF}")
[ -n "${TAGS:-}" ] && COMMON+=(--tags "${TAGS}")
run() { REQUIRE='torch, pandas, sklearn' bash experiments/py.sh "$@"; }

echo "holdout ${MODE:-score}  host $(hostname)  $(date "+%Y-%m-%dT%H:%M:%S")  T=${TAIL_TEMP} c=${TAIL_CUTOFF} tags='${TAGS:-}'"
status=0
case "${MODE:-score}" in
  score)
    SHARD="${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}"
    # Each scorer skips runs it has already scored, so a rerun is incremental.
    # All three run even if one fails; the task exits non-zero if any did.
    run experiments/evaluate_paper_metrics.py "${COMMON[@]}" --shard "${SHARD}" \
        --out-dir "${OUTDIR}" ${EXTRA:-} || status=1
    run experiments/evaluate_cov_frobenius.py "${COMMON[@]}" --shard "${SHARD}" \
        --out-dir "${OUTDIR}" ${EXTRA:-} || status=1
    run experiments/evaluate_mmd.py "${COMMON[@]}" --shard "${SHARD}" \
        --out-dir "${OUTDIR}" ${EXTRA:-} || status=1
    ;;
  collect)
    run experiments/evaluate_cov_frobenius.py "${COMMON[@]}" --collect --out-dir "${OUTDIR}" || status=1
    run experiments/evaluate_mmd.py "${COMMON[@]}" --collect --out-dir "${OUTDIR}" || status=1
    ;;
  aggregate)
    run experiments/holdout_aggregate.py --manifest "${MANIFEST}" \
        --mean-root "${MEAN_ROOT}" --out-dir "${AGG_DIR}" || status=1
    ;;
  *) echo "FATAL: MODE must be score|collect|aggregate" >&2; exit 2 ;;
esac
echo "finished $(date "+%Y-%m-%dT%H:%M:%S") status=${status}"
exit "${status}"

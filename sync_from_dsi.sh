#!/usr/bin/env bash
# Pull GOLD-matrix RESULTS back from DSI -> local (reverse of sync_to_dsi.sh).
#
# OUTPUTS-ONLY by design: this never touches your local src/ experiments/ configs/,
# which are your source of truth. The DSI checkout may carry DSI-side edits and an
# older commit, and would clobber your local work if pulled wholesale.
#
# WHAT IT COSTS (measured on the local mirror, 2026-08-31: 17 GB, 1768 run dirs)
#   *.pt checkpoints     8.8 GB   52%
#   z_latents.parquet    7.9 GB   47%
#   png curves/plots     217 MB    1%
#   csv (incl. metrics)  108 MB
#   json (incl. metrics)   6 MB
#   -> metrics json+csv alone is 32 MB, 0.2% of the tree.
# So 98% of a full pull is two file kinds most analyses never open. --no-ckpt on
# its own only halves it; it leaves the 7.9 GB of z_latents.parquet behind. Reach
# for --slim (both) or --scores-only unless you specifically need checkpoints.
#
# Usage:
#   ./sync_from_dsi.sh                     # EVERYTHING (17 GB fresh; incremental after)
#   ./sync_from_dsi.sh --slim              # no .pt, no z_latents  -> ~330 MB, the usual case
#   ./sync_from_dsi.sh --scores-only       # metrics*.json / metrics*.csv only -> ~32 MB
#   ./sync_from_dsi.sh --no-ckpt           # skip *.pt (leaves z_latents.parquet!)
#   ./sync_from_dsi.sh --no-latents        # skip z_latents.parquet (leaves *.pt)
#
#   Narrow by WHAT, not just by file kind -- this is usually the real fix:
#   ./sync_from_dsi.sh --cohort hmc_qc_sparsity        # one cohort dir
#   ./sync_from_dsi.sh --only 'hmc_qc_sparsity_*'      # run dirs matching a glob
#   ./sync_from_dsi.sh --cohort hmc_qc --only '*_ltn_*' --slim
#
#   A sweep that writes OUTSIDE outputs/gold needs --root, or nothing is pulled:
#   ./sync_from_dsi.sh --root outputs/sec331 --slim    # the section-3.3.1 sweep
#   ./sync_from_dsi.sh --root outputs/sec331 --scores-only
#
#   Skip run dirs that are still TRAINING (repeatable; a partial
#   training_history.csv looks finished once it is local):
#   ./sync_from_dsi.sh --root outputs/sec331_100k --slim \
#       --exclude-run hmc_qc_plntree_lowrank_uzmhattn
#
#   ./sync_from_dsi.sh --dry-run --slim    # list + total size, transfer nothing
#   ./sync_from_dsi.sh --vamp-only         # ONLY metrics_vamp.json / metrics_per_batch_vamp.csv
#   ./sync_from_dsi.sh --no-hmc-denovo     # skip outputs/gold/hmc_denovo/ (~388 batches, slowest)
#
# Safe to re-run any time (incremental; no --delete, so it never removes local files).
set -euo pipefail

REMOTE_USER="dpurizhansky"
REMOTE_HOST="login.ds.uchicago.edu"
REMOTE_DIR="microbiome"                      # relative to the remote $HOME
LOCAL="$(cd "$(dirname "$0")" && pwd)"
REMOTE="${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}"
# One shared ssh connection + keepalives + retry-on-drop (see dsi_common.sh).
source "${LOCAL}/dsi_common.sh"

FILTER=()          # file-kind excludes / includes
EXCL=()            # whole run dirs to skip (--exclude-run), applied FIRST
ROOT_SUB="outputs/gold"   # which tree of runs to pull (--root)
COHORT=""          # restrict to <ROOT_SUB>/<COHORT>/
ONLY=""            # restrict to run dirs matching this glob
DRY=()
# --include='*/' makes rsync descend everywhere, which would otherwise leave an
# empty local dir for every NON-matching run. -m drops those from the transfer.
PRUNE=()
SKIP_LOGS=0
SKIP_LEGACY=0
LABEL="everything"

die() { echo "sync_from_dsi: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --vamp-only)
      echo "==> pulling ONLY metrics_vamp.json / metrics_per_batch_vamp.csv from outputs/gold/"
      mkdir -p "${LOCAL}/outputs/gold"
      rsync_retry -avzP --include='*/' --include='metrics_vamp.json' \
        --include='metrics_per_batch_vamp.csv' --exclude='*' \
        "${REMOTE}/outputs/gold/" "${LOCAL}/outputs/gold/"
      N=$(find "${LOCAL}/outputs/gold" -name 'metrics_vamp.json' 2>/dev/null | wc -l | tr -d ' ')
      echo "done. ${N} metrics_vamp.json files present locally."
      exit 0
      ;;
    --scores-only)
      # The scoreboard and every ranking table read only these.
      FILTER+=(--include='*/' --include='metrics*.json' --include='metrics*.csv' --exclude='*')
      PRUNE=(-m); SKIP_LOGS=1; SKIP_LEGACY=1; LABEL="metrics only (~32 MB)"
      ;;
    --slim)
      FILTER+=(--exclude='*.pt' --exclude='z_latents.parquet')
      LABEL="no checkpoints, no latents (~330 MB)"
      ;;
    --no-ckpt)    FILTER+=(--exclude='*.pt');            LABEL="no checkpoints (still ~8 GB of z_latents!)" ;;
    --no-latents) FILTER+=(--exclude='z_latents.parquet'); LABEL="no latents (still ~9 GB of checkpoints!)" ;;
    --no-hmc-denovo) FILTER+=(--exclude='hmc_denovo/') ;;
    --exclude-run)
      # Skip one run dir by NAME, at any depth. The case this exists for: a run
      # still TRAINING on the cluster. --slim already drops its half-written
      # *.pt, but its training_history.csv is being appended to, and a truncated
      # copy of that is indistinguishable locally from a finished run -- every
      # epoch-count and per-epoch-time table would quietly read the wrong thing.
      # Repeatable. Excluding a directory stops rsync descending into it at all.
      [ $# -ge 2 ] || die "--exclude-run needs a run-dir name"
      EXCL+=(--exclude="$2/"); shift
      ;;
    --root)
      # Every sweep that writes somewhere other than outputs/gold needs this;
      # without it the pull silently transfers nothing and reports "0 run dirs".
      [ $# -ge 2 ] || die "--root needs a path (e.g. --root outputs/sec331)"
      ROOT_SUB="${2%/}"; SKIP_LEGACY=1; shift
      ;;
    --cohort)
      [ $# -ge 2 ] || die "--cohort needs a value (e.g. --cohort hmc_qc_sparsity)"
      COHORT="$2"; shift
      ;;
    --only)
      [ $# -ge 2 ] || die "--only needs a glob (e.g. --only 'hmc_qc_sparsity_*')"
      ONLY="$2"; shift
      ;;
    --dry-run|-n) DRY=(--dry-run) ;;
    -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
    *) die "unknown option '$1' (try --help)" ;;
  esac
  shift
done

# --only restricts to run directories whose NAME matches the glob, at any depth
# under the sync root: --include='*/' lets rsync descend, the '***' suffix takes a
# matching directory and everything inside it, the trailing --exclude drops the rest.
#
# ORDER IS LOAD-BEARING. rsync applies the FIRST matching rule, and '***' matches
# the directory's files too -- so the file-kind excludes must come BEFORE it. With
# them after, `--only X --slim` silently pulls every .pt and .parquet back in and
# --slim does nothing at all. (Verified against a synthetic tree, 2026-08-31.)
if [ -n "${ONLY}" ]; then
  FILTER=(--include='*/' ${FILTER[@]+"${FILTER[@]}"} --include="**/${ONLY}/***" --exclude='*')
  PRUNE=(-m)
  LABEL="${LABEL} , run dirs matching '${ONLY}'"
fi

# A cohort narrows the sync ROOT, so it costs nothing to enumerate the rest.
SRC_SUB="${ROOT_SUB}/"
DST_SUB="${ROOT_SUB}/"
if [ -n "${COHORT}" ]; then
  SRC_SUB="${ROOT_SUB}/${COHORT}/"
  DST_SUB="${ROOT_SUB}/${COHORT}/"
  LABEL="${LABEL} , cohort '${COHORT}'"
fi
[ "${ROOT_SUB}" != "outputs/gold" ] && LABEL="${LABEL} , root '${ROOT_SUB}'"

[ ${#DRY[@]} -gt 0 ] && echo "(DRY RUN — nothing will be written)"
echo "==> pulling: ${LABEL}"

echo "==> [1/3] run outputs  (${SRC_SUB}<config>/)"
mkdir -p "${LOCAL}/${DST_SUB}"
rsync_retry -avzP --stats "${DRY[@]+${DRY[@]}}" ${PRUNE[@]+"${PRUNE[@]}"} \
  ${EXCL[@]+"${EXCL[@]}"} --exclude='__pycache__/' \
  ${FILTER[@]+"${FILTER[@]}"} \
  "${REMOTE}/${SRC_SUB}" \
  "${LOCAL}/${DST_SUB}" \
  || echo "    (nothing at ${SRC_SUB} yet)"

if [ "${SKIP_LOGS}" = "0" ]; then
  echo "==> [2/3] SLURM per-task logs  (gold_* / sigz_* / sec331_* / paper_metrics_* / holdout_*)"
  mkdir -p "${LOCAL}/dsi_logs"
  rsync_retry -avzP "${DRY[@]+${DRY[@]}}" \
    --include='gold_*.log' --include='sigz_*.log' --include='master_zoo_*.log' \
    --include='score_zoo_*.log' --include='sec331_*.log' \
    --include='paper_metrics_*.log' --include='holdout_*.log' --exclude='*' \
    "${REMOTE}/" "${LOCAL}/dsi_logs/"
else
  echo "==> [2/3] SLURM logs skipped (--scores-only)"
fi

if [ "${SKIP_LEGACY}" = "0" ] && [ -z "${COHORT}" ] && [ -z "${ONLY}" ]; then
  echo "==> [3/3] legacy zoo outputs (if any)"
  if rsync_retry -avzP "${DRY[@]+${DRY[@]}}" --exclude='__pycache__/' \
       ${FILTER[@]+"${FILTER[@]}"} \
       "${REMOTE}/outputs/treevae_master_zoo/" \
       "${LOCAL}/outputs/treevae_master_zoo/" 2>/dev/null; then :; else
    echo "    (no legacy master_zoo outputs — skipping)"
  fi
else
  echo "==> [3/3] legacy zoo outputs skipped (narrowed pull)"
fi

echo
echo "Done. Local results under:"
echo "  ${LOCAL}/${DST_SUB}"
[ "${SKIP_LOGS}" = "0" ] && echo "  ${LOCAL}/dsi_logs/           (SLURM per-task logs)"

CKPTS=$(find "${LOCAL}/${ROOT_SUB}" -name best_model.pt 2>/dev/null | wc -l | tr -d ' ')
SCORED=$(find "${LOCAL}/${ROOT_SUB}" \( -name metrics.json -o -name metrics_paper.json \) \
         2>/dev/null | wc -l | tr -d ' ')
RUNS=$(find "${LOCAL}/${ROOT_SUB}" -mindepth 2 -maxdepth 2 -type d 2>/dev/null | wc -l | tr -d ' ')
echo "  local: ${RUNS} run dirs, ${CKPTS} with a checkpoint, ${SCORED} scored"
if [ "${RUNS}" = "0" ]; then
  echo
  echo "  NOTE: nothing pulled. Check the jobs actually ran:"
  echo "    ssh ${REMOTE_USER}@${REMOTE_HOST} 'cd ${REMOTE_DIR} && squeue -u ${REMOTE_USER}; head -8 gold_*_0.log'"
fi

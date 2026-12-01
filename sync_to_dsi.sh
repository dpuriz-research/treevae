#!/usr/bin/env bash
set -euo pipefail

SRC="$(cd "$(dirname "$0")" && pwd)/"
REMOTE_DIR="~/microbiome"
# One shared ssh connection + keepalives + retry-on-drop (see dsi_common.sh).
source "${SRC}dsi_common.sh"

dsi_ssh "mkdir -p ${REMOTE_DIR}" || { dsi_diagnose; exit 1; }

# Push SOURCE, not results. Everything excluded here is either produced on the
# cluster and pulled back by sync_from_dsi.sh, or is local-only history that the
# cluster has no use for. Sizes measured 2026-08-11.
#
#   archive/ 3.4G          retired code + stale run dirs; local history only
#   outputs_archive/ 1.7G  ditto
#   outputs/ 7.9G          the cluster WRITES these; pushing local copies up
#                          wastes bandwidth and can clobber a newer remote run
#                          with an older local one (rsync is newer-wins by mtime,
#                          but a re-pulled file can carry a stale mtime)
#   logs/, dsi_logs/       local run logs; dsi_logs is literally pulled FROM there
#
# Net effect: the sync is the repo's code+configs, a few MB, seconds instead of
# tens of minutes.
#
# ONE EXCEPTION to "outputs/ is never pushed", added 2026-09-22. The LTN
# temperature h^2 array reads inputs that exist only here, because the
# 2026-09-08 temperature investigation ran on the laptop: the cached cohort
# bundles, the winning LTN run per cohort, and the calibrated settings. They
# cannot be rebuilt on the cluster and still describe the same draws -- the
# bundle's counts are a seeded resample whose RNG stream differs across
# platforms -- so the .pt files themselves have to travel. 185 MB once; rsync
# skips them on every later sync. Anything else under outputs/ is still
# excluded, so this cannot clobber a cluster-written run.
#
# The include lines come BEFORE the exclude because rsync takes the FIRST
# matching rule: the two directory includes let it descend, the file patterns
# admit the inputs, and "outputs/**" drops everything else inside.
RSYNC_TEMP_INPUTS=(
  --include="outputs/"
  --include="outputs/sec331_investigation_20260908/"
  --include="outputs/sec331_investigation_20260908/*_bundle.pt"
  --include="outputs/sec331_investigation_20260908/winners.csv"
  --include="outputs/sec331_investigation_20260908/*_temperature_selected.json"
  --include="outputs/sec331_investigation_20260908/*_temperature_evaluation.csv"
  --include="outputs/sec331_investigation_20260908/*_temperature_evaluation_batches.csv"
  --exclude="outputs/**"
)

rc=0
rsync_retry -avzP \
  --exclude=".DS_Store" \
  --exclude="__pycache__/" \
  --exclude=".git/" \
  --exclude="logs/" \
  --exclude="dsi_logs/" \
  --exclude="archive/" \
  --exclude="outputs_archive/" \
  "${RSYNC_TEMP_INPUTS[@]}" \
  --exclude="scratch_logs/" \
  --exclude=".dashboard_run_history/" \
  --exclude=".dashboard_workspace/" \
  "${SRC}" "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/" || rc=$?
if [ "${rc}" != 0 ]; then
  dsi_diagnose
  exit "${rc}"
fi
echo "sync to ${REMOTE_HOST}:${REMOTE_DIR} complete"

#!/usr/bin/env bash
# Queue the LTN temperature h^2 scoring. Runs from EITHER side:
#
#   on the DSI login node (the normal path -- sbatch is present):
#       cd ~/microbiome && ./experiments/sec331_temperature_h2_submit.sh
#     preflights the inputs and submits the three jobs. Nothing is pushed;
#     ./sync_to_dsi.sh already carried the inputs (see below).
#
#   on the laptop (no sbatch -- pushes and submits over ssh):
#       ./experiments/sec331_temperature_h2_submit.sh
#
#   --dry-run / -n   print every command, change nothing
#   --no-source      laptop mode: skip ./sync_to_dsi.sh, still push the inputs
#   --push-only      laptop mode: push + preflight, do not submit
#   --submit-only    skip the push
#
# WHAT RUNS: two arrays and an aggregate held on both.
#   cMD  60 tasks (4 cohorts x 3 draw seeds x 5 selected controls), 3h, %16
#   HMC  15 tasks (1 cohort  x 3 draw seeds x 5 selected controls), 6h, %8
#   aggregate  1 task, refuses unless all 75 cells are present
# No training and no GPU: each task reloads an existing LTN checkpoint, replays
# that cell's temperature draw, and fits the thesis RDR estimator for prior
# generation and posterior reconstruction.
#
# INPUTS. The array reads four things that exist only on the laptop, because the
# 2026-09-08 temperature investigation ran there: <cohort>_bundle.pt, winners.csv,
# <cohort>_temperature_selected.json, and the published <cohort>_temperature_
# evaluation*.csv that the aggregate's drift check compares against.
# sync_to_dsi.sh carries exactly those (its one documented exception to "never
# push outputs/"), so on the cluster this script only has to check and submit.
#
# THE DRIFT CHECK. Each task also recomputes Bray--Curtis and richness with the
# ORIGINAL estimators. Replaying the draw is bit-exact on the laptop, so if the
# recomputed BC matches <cohort>_temperature_evaluation.csv then the new h^2
# describes the same samples as the published Bray--Curtis table and the two can
# be reported side by side. If it does not, torch's RNG stream differs on the
# cluster: the h^2 numbers are still valid but describe different draws, and the
# honest fix is to run all 75 cells on one machine.
set -euo pipefail

REMOTE_USER="dpurizhansky"
REMOTE_HOST="login.ds.uchicago.edu"
REMOTE_DIR="microbiome"
INVEST="outputs/sec331_investigation_20260908"

DRY=0; DO_PUSH=1; DO_SUBMIT=1; DO_SOURCE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run|-n)  DRY=1 ;;
    --submit-only) DO_PUSH=0 ;;
    --push-only)   DO_SUBMIT=0 ;;
    --no-source)   DO_SOURCE=0 ;;
    -h|--help)     sed -n '1,38p' "$0"; exit 0 ;;
    *) echo "unknown flag: $1" >&2; exit 2 ;;
  esac
  shift
done

cd "$(dirname "$0")/.."
[ -d "${INVEST}" ] || { echo "FATAL: ${INVEST} not found; run from the repo." >&2; exit 1; }

# sbatch present means we are already on the cluster, so there is nothing to
# push and no ssh hop to make.
if command -v sbatch >/dev/null 2>&1; then MODE=dsi; else MODE=laptop; fi
echo "== mode: ${MODE}" >&2

run() {
  { printf '+'; printf ' %q' "$@"; printf '\n'; } >&2
  [ "${DRY}" = 1 ] || "$@"
}

# ── preflight: every input the array will open, checked once instead of 75 times
PREFLIGHT=$(cat <<'EOS'
set -euo pipefail
cd "${1:-$HOME/microbiome}"
INVEST=outputs/sec331_investigation_20260908
fail=0
for c in combined4 combined10 disease_nonnewborn healthy_nonnewborn hmc_qc; do
  for f in "${INVEST}/${c}_bundle.pt" "${INVEST}/${c}_temperature_selected.json"; do
    [ -s "$f" ] || { echo "MISSING $f"; fail=1; }
  done
done
[ -s "${INVEST}/winners.csv" ] || { echo "MISSING ${INVEST}/winners.csv"; fail=1; }
while IFS=, read -r cohort run; do
  [ -s "outputs/sec331/${cohort}/${run}/best_model.pt" ] \
    || { echo "MISSING checkpoint outputs/sec331/${cohort}/${run}/best_model.pt"; fail=1; }
done < <(python3 - <<'PY'
import csv
with open("outputs/sec331_investigation_20260908/winners.csv") as fh:
    for row in csv.DictReader(fh):
        if row["family"] == "ltn":
            print(f"{row['cohort']},{row['run_name']}")
PY
)
if [ "$fail" = 0 ]; then
  echo "PREFLIGHT OK"
else
  echo "PREFLIGHT FAILED -- if bundles are missing, run ./sync_to_dsi.sh from the laptop"
  exit 1
fi
EOS
)

SUBMIT=$(cat <<'EOS'
set -euo pipefail
cd "${1:-$HOME/microbiome}"
cmd=$(sbatch --parsable experiments/sec331_temperature_h2_cmd.sbatch)
echo "cMD array ${cmd} (60 tasks)"
hmc=$(sbatch --parsable experiments/sec331_temperature_h2_hmc.sbatch)
echo "HMC array ${hmc} (15 tasks)"
# afterok on BOTH: the aggregate refuses unless all 75 cells exist, so holding
# it on one array only would fail later and more confusingly.
agg=$(sbatch --parsable --dependency="afterok:${cmd}:${hmc}" \
        experiments/sec331_temperature_h2_aggregate.sbatch)
echo "aggregate ${agg} (held on ${cmd} and ${hmc})"
squeue -u "$USER" -o '%.10i %.14j %.8T %.10M %R' | head -20
EOS
)

if [ "${MODE}" = laptop ] && [ "${DO_PUSH}" = 1 ]; then
  if [ "${DO_SOURCE}" = 1 ]; then
    echo "== pushing source and temperature inputs" >&2
    run ./sync_to_dsi.sh
  else
    echo "== skipping ./sync_to_dsi.sh (--no-source); pushing inputs only" >&2
    run rsync -avzP \
      --include='*/' \
      --include='*_bundle.pt' \
      --include='winners.csv' \
      --include='*_temperature_selected.json' \
      --include='*_temperature_evaluation.csv' \
      --include='*_temperature_evaluation_batches.csv' \
      --exclude='*' \
      "${INVEST}/" \
      "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}/${INVEST}/"
  fi
fi

echo "== preflight" >&2
if [ "${MODE}" = dsi ]; then
  run bash -c 'bash -s "$PWD"' <<<"${PREFLIGHT}"
else
  run ssh "${REMOTE_USER}@${REMOTE_HOST}" "bash -s ${REMOTE_DIR}" <<<"${PREFLIGHT}"
fi

[ "${DO_SUBMIT}" = 1 ] || { echo "preflight done; not submitting (--push-only)" >&2; exit 0; }

echo "== submitting" >&2
if [ "${MODE}" = dsi ]; then
  run bash -c 'bash -s "$PWD"' <<<"${SUBMIT}"
else
  run ssh "${REMOTE_USER}@${REMOTE_HOST}" "bash -s ${REMOTE_DIR}" <<<"${SUBMIT}"
fi

cat >&2 <<'EOF'

When the aggregate job finishes, pull the results to the laptop:
  ./sync_from_dsi.sh --root outputs/sec331_investigation_20260908 --slim
(--slim, NOT --scores-only: that flag only matches metrics*.json / metrics*.csv,
which these files are not. --slim excludes *.pt, so the bundles are not dragged
back down.) Then read temperature_h2_summary.csv and
temperature_h2_drift_check.csv in that directory.
EOF

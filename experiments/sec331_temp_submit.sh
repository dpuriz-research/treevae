#!/usr/bin/env bash
# Tail-temperature arms: re-score EXISTING checkpoints at generation-time
# temperature settings. No training, no GPU -- the tail temperature is applied
# in generate()/reconstruct() and the likelihood never sees it, so one
# checkpoint scores at every setting (treevae.tail_temp).
#
#   ./experiments/sec331_temp_submit.sh --dry-run     # print the sbatch lines
#   ./experiments/sec331_temp_submit.sh
#
# Knobs (environment):
#   ROOTS   space-separated run roots      default: "sec331 sec331_pln"
#   GRID    space-separated T,c pairs      default: the 4 calibrated settings
#   SHARDS  array width per arm            default: 6
#
# WHY THESE DEFAULTS
#   ROOTS  - sec331 and sec331_pln are the two roots the section-3.3.1 tables
#            draw on (PLN/PLN-Tree rows come from sec331_pln; sec331's own
#            pln/plntree cells are the pre-rewrite aliases). Add
#            sec331_rootdepth / sec331_latent explicitly if a temperature x
#            depth or temperature x latent interaction is actually reported.
#   FILTER - sec331 and sec331_pln carry the decoder in the RUN NAME, so
#            --name-filter uzmhattn selects the mhattn reference cell the arm
#            was specified at (135 and 45 runs). sec331_rootdepth /
#            sec331_latent / sec331_hetero do NOT carry it in the name -- a
#            filter there would silently select nothing -- so they run whole.
#
# EVERY ARM WRITES ITS OWN FILES, so nothing overwrites the baseline:
#   <run>/metrics_paper_T<t>_c<c>.json
#   <root>/_paper_metrics_scoreboard_T<t>_c<c>_shard<i>of<n>.csv
# T=1 keeps the historical names and is NOT emitted here.
#
# EXTRA is passed through the ENVIRONMENT, not --export=ALL,VAR=..., because it
# carries spaces and SLURM's --export parses its own comma/equals list.
set -euo pipefail

ROOTS="${ROOTS:-sec331 sec331_pln}"
GRID="${GRID:-0.3,0.001 0.3,0.01 0.5,0.001 0.5,0.01}"
SHARDS="${SHARDS:-6}"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." && pwd)"; do
  [ -n "${cand}" ] && [ -f "${cand}/experiments/sec331_score.sbatch" ] && { ROOT="${cand}"; break; }
done
[ -z "${ROOT:-}" ] && { echo "FATAL: run me from the repo root." >&2; exit 1; }
cd "${ROOT}"

n_sub=0
for root in ${ROOTS}; do
  [ -d "outputs/${root}" ] || { echo "SKIP ${root}: outputs/${root} does not exist"; continue; }
  case "${root}" in
    sec331|sec331_pln) filt="--name-filter uzmhattn" ;;
    *)                 filt="" ;;
  esac
  for pair in ${GRID}; do
    T="${pair%%,*}"; C="${pair##*,}"
    extra="--overwrite --tail-temp ${T} --tail-cutoff ${C} ${filt}"
    if [ "${DRY}" = "1" ]; then
      echo "RUNS_ROOT=outputs/${root} EXTRA=\"${extra}\" sbatch --array=0-$((SHARDS-1)) experiments/sec331_score.sbatch"
      continue
    fi
    # capture sbatch's exit code explicitly: a submission rejected on a QOS
    # limit prints to stderr and would otherwise be lost in the pipeline,
    # leaving a silently missing arm.
    out=$(RUNS_ROOT="outputs/${root}" EXTRA="${extra}" \
          sbatch --array=0-$((SHARDS-1)) experiments/sec331_score.sbatch 2>&1) || {
      echo "FAILED  ${root}  T=${T} c=${C}: ${out}" >&2; continue; }
    echo "${out}   <- ${root}  T=${T} c=${C}"
    n_sub=$((n_sub+1))
  done
done
if [ "${DRY}" = "0" ]; then
  echo "submitted ${n_sub} arms ($((n_sub*SHARDS)) array tasks)"
fi

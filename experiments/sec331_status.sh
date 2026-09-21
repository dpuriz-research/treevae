#!/usr/bin/env bash
# Did the section-3.3.1 sweep actually run? Answers it from what is ON DISK,
# not from what SLURM says -- a task can report COMPLETED and still have
# written nothing (that exact failure has happened here: an empty config
# directory made every task exit 0 in seconds, see gold.sbatch's comment).
#
#   ./experiments/sec331_status.sh              # config vs trained vs scored
#   ./experiments/sec331_status.sh --missing    # name every cell that is absent
#   ./experiments/sec331_status.sh 1599963      # + the SLURM state breakdown
#
#   --root NAME targets a sweep that is not sec331 (configs/treevae/NAME +
#   outputs/NAME). Without it this reports on sec331 no matter which sweep you
#   meant, which reads as "complete" for a sweep it never looked at -- the same
#   trap sync_from_dsi.sh needed its own --root to close:
#   ./experiments/sec331_status.sh --root sec331_latent --missing
#
#   STALE run dirs (on disk, no config) are reported too. They are not
#   harmless: a superseded generation left in place gets picked up by any
#   scoreboard globbing the run root, silently mixing two sweeps.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
SWEEP="sec331"

SHOW_MISSING=0
JOBIDS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --missing) SHOW_MISSING=1 ;;
    --root) shift; SWEEP="${1:?--root needs a sweep name}" ;;
    --root=*) SWEEP="${1#--root=}" ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) JOBIDS+=("$1") ;;
  esac
  shift
done

CFG_ROOT="configs/treevae/${SWEEP}"
RUN_ROOT="outputs/${SWEEP}"
if [ ! -d "${CFG_ROOT}" ]; then
  echo "FATAL: no config root at ${CFG_ROOT}" >&2
  echo "       available: $(ls -d configs/treevae/sec331* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')" >&2
  exit 1
fi
echo "sweep ${SWEEP}   configs ${CFG_ROOT}   runs ${RUN_ROOT}"

total_cfg=0; total_run=0; total_score=0
for group in cmd hmc; do
  d="${CFG_ROOT}/${group}"
  [ -d "$d" ] || { echo "  (${d} missing)"; continue; }
  # every config names its own out_dir, so compare against THAT rather than
  # guessing the layout from the filename
  cfgs=$(find "$d" -maxdepth 1 -name '*.json' | wc -l | tr -d ' ')
  trained=0; scored=0; missing=()
  while IFS= read -r f; do
    od=$(sed -n 's/.*"out_dir"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$f")
    # A LOCAL mirror pulled with --slim has no *.pt at all, which would make
    # every cell read as "missing" here. training_history.csv is written by the
    # same run and is never excluded, so it is the portable evidence that the
    # cell trained; the checkpoint is the stronger signal when it is present.
    if [ -f "${od}/best_model.pt" ] || [ -f "${od}/training_history.csv" ]; then
      trained=$((trained+1))
    else missing+=("$(basename "$f" .json)"); fi
    [ -f "${od}/metrics_paper.json" ] && scored=$((scored+1))
  done < <(find "$d" -maxdepth 1 -name '*.json' | sort)
  printf "%-4s  configs %3d   trained %3d   scored %3d" "$group" "$cfgs" "$trained" "$scored"
  [ "$trained" -eq "$cfgs" ] && printf "   TRAINING COMPLETE" || printf "   %d missing" "$((cfgs-trained))"
  printf "\n"
  if [ "${SHOW_MISSING}" = "1" ] && [ "${#missing[@]}" -gt 0 ]; then
    printf '        %s\n' "${missing[@]}"
  fi
  total_cfg=$((total_cfg+cfgs)); total_run=$((total_run+trained)); total_score=$((total_score+scored))
done
echo "----"
echo "total configs ${total_cfg}   trained ${total_run}   scored ${total_score}"

# A run dir with no checkpoint is a crashed cell, not an absent one -- worth
# separating, because it means the task DID start.
empty=$(find "${RUN_ROOT}" -mindepth 2 -maxdepth 2 -type d 2>/dev/null \
        | while read -r r; do [ -f "$r/best_model.pt" ] || echo "$r"; done | wc -l | tr -d ' ')
[ "${empty}" != "0" ] && echo "NOTE: ${empty} run dirs have no best_model.pt (died mid-run, OR you pulled with --slim, which excludes *.pt)"

# STALE: a run dir no config points at. Left behind when a sweep is regenerated
# under different arm names, and invisible to every count above -- which is why
# it is checked here rather than inferred from the totals.
want_list=$(find "${CFG_ROOT}" -name '*.json' -exec \
  sed -n 's/.*"out_dir"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' {} \; | sort -u)
have_list=$(find "${RUN_ROOT}" -mindepth 2 -maxdepth 2 -type d 2>/dev/null | sort -u)
stale=$(comm -13 <(echo "${want_list}") <(echo "${have_list}") | sed '/^$/d')
n_stale=$(echo "${stale}" | sed '/^$/d' | wc -l | tr -d ' ')
if [ "${n_stale}" != "0" ]; then
  echo "WARNING: ${n_stale} STALE run dirs on disk with no config -- a scoreboard"
  echo "         globbing ${RUN_ROOT} WILL pick these up and mix generations."
  echo "${stale}" | sed 's/^/         /' | head -20
fi

for j in ${JOBIDS[@]+"${JOBIDS[@]}"}; do
  echo
  echo "=== SLURM job ${j} (-X: one row per array task, not per step) ==="
  sacct -j "${j}" -X -n -o State 2>/dev/null | sort | uniq -c || echo "  (sacct unavailable)"
  echo "  non-COMPLETED tasks:"
  sacct -j "${j}" -X -n -o JobID,State,ExitCode 2>/dev/null \
    | grep -v COMPLETED | head -20 || true
done

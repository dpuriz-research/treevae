#!/usr/bin/env bash
# Submit covariance-Frobenius scoring for every run the thesis presents.
# Run on the DSI login node from the repo root, after ./sync_to_dsi.sh:
#   cd ~/microbiome
#   ./experiments/cov_frobenius_submit.sh --dry-run    # preflight + print sbatch lines
#   ./experiments/cov_frobenius_submit.sh
#
# Five arrays, inference only, all reading experiments/thesis_runs.tsv:
#   baseline   every non-temperature tag (1,441 runs), 32 shards
#   4 x temp   the 115 sec331_100k mhattn cells at each tail setting the
#              thesis shows (T/c = 0.5/1e-3, 0.3/1e-3, 0.5/1e-2, 0.3/1e-2), 8 shards
# plus one 1-task COLLECT job per array (afterany, so a failed shard does not
# block it) that writes outputs/_cov_frobenius/metrics_cov_all*.csv and lists
# any run without a score.
#
# Pull the results back with
#   ./sync_from_dsi.sh --root outputs/_cov_frobenius --scores-only
# (and per root, --root outputs/<root> --scores-only, for the per-run JSON/CSV).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DRY=0
case "${1:-}" in
  --dry-run|-n) DRY=1 ;;
  "") ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

# PREFIX/SCRIPT select the measure; experiments/mmd_submit.sh sets them for
# MMD^2 (evaluate_mmd.py takes the same flags and tags).
PREFIX="${PREFIX:-covfrob}"
export SCRIPT="${SCRIPT:-experiments/evaluate_cov_frobenius.py}"
echo "scorer: ${SCRIPT}"

MANIFEST=experiments/thesis_runs.tsv
[ -f "${MANIFEST}" ] || { echo "FATAL: ${MANIFEST} missing; run thesis_runs.py and sync" >&2; exit 1; }

# ── preflight: every manifest run should still have its checkpoint here ──────
MISSING="outputs/_${PREFIX}_missing_checkpoints.txt"
mkdir -p "$(dirname "${MISSING}")"
total=0; missing=0; : > "${MISSING}"
while IFS=$'\t' read -r run_dir _bundle _config _tags; do
  case "${run_dir}" in ""|"#"*|run_dir) continue ;; esac
  total=$((total + 1))
  if [ ! -f "${run_dir}/best_model.pt" ]; then
    missing=$((missing + 1)); echo "${run_dir}" >> "${MISSING}"
  fi
done < "${MANIFEST}"
echo "preflight: ${total} manifest runs, ${missing} without best_model.pt"
if [ "${missing}" -gt 0 ]; then
  echo "  by root:"; cut -d/ -f2 "${MISSING}" | sort | uniq -c | sed 's/^/    /'
  echo "  full list: ${MISSING} (these will be logged FAILED)"
fi

submit() {   # submit <name> <array> <dependency-or-empty> VAR=VALUE...
  local name="$1" array="$2" dep="$3"; shift 3
  local cmd=(sbatch --parsable --job-name="${name}" --array="${array}"
             --output="sec331_${name}_%A_%a.log")
  [ -n "${dep}" ] && cmd+=(--dependency="afterany:${dep}")
  cmd+=(experiments/cov_frobenius.sbatch)
  if [ "${DRY}" = 1 ]; then
    echo "$* ${cmd[*]}" >&2; echo "DRY"
  else
    local out; out=$(env "$@" "${cmd[@]}")
    echo "${out%%;*}"              # --parsable may append ";<cluster>"
  fi
}

arm() {      # arm <label> <shards> VAR=VALUE...
  local label="$1" shards="$2"; shift 2
  local jid
  jid=$(submit "${PREFIX}${label}" "0-$((shards - 1))" "" "$@")
  submit "${PREFIX}${label}_collect" "0" "${jid}" COLLECT=1 "$@" >/dev/null
  echo "  ${label:-baseline}: array ${jid} (${shards} shards) + collect"
}

echo "submitting:"
arm ""          32 TAGS= TAIL_TEMP=1.0 TAIL_CUTOFF=0.001
arm _T05c001     8 TAGS=temp_T0.5_c0.001 TAIL_TEMP=0.5 TAIL_CUTOFF=0.001
arm _T03c001     8 TAGS=temp_T0.3_c0.001 TAIL_TEMP=0.3 TAIL_CUTOFF=0.001
arm _T05c01      8 TAGS=temp_T0.5_c0.01  TAIL_TEMP=0.5 TAIL_CUTOFF=0.01
arm _T03c01      8 TAGS=temp_T0.3_c0.01  TAIL_TEMP=0.3 TAIL_CUTOFF=0.01

if [ "${DRY}" = 1 ]; then
  echo "dry run complete; nothing submitted"
else
  echo "submitted 5 scoring arrays (64 tasks) + 5 collect jobs"
fi

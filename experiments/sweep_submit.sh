#!/usr/bin/env bash
# Generic held-out sweep driver on RCC Midway3, for any sweep laid out as
#   experiments/<SWEEP>_runs.tsv, configs/treevae/<SWEEP>/cmd/*.json, outputs/<SWEEP>/
# (gen_cmd_uncond.py -> SWEEP=uncond, gen_cmd_nodec.py -> SWEEP=nodec).
#
#   SWEEP=uncond ./experiments/sweep_submit.sh preflight   # 2-epoch smoke runs of PREFLIGHT cells
#   SWEEP=uncond ./experiments/sweep_submit.sh train       # one array over configs without a best_model.pt
#   SWEEP=uncond ./experiments/sweep_submit.sh score       # baseline pass (+ one per temp_* tag), then aggregate
#   SWEEP=uncond ./experiments/sweep_submit.sh status
#   SWEEP=uncond ./experiments/sweep_submit.sh --dry-run <stage>
#
# Environment: SWEEP (required), PREFLIGHT (comma list of config basenames;
# default: the first and last s0 configs), ACCOUNT (pi-marlee), PARTITION
# (caslake), THROTTLE (96), SHARDS (8), TIME_TRAIN. Collect/aggregate run as
# single tasks (--array=0 overrides holdout_score.sbatch's 64-task header).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"
: "${SWEEP:?set SWEEP, e.g. SWEEP=uncond}"
DRY=0
if [ "${1:-}" = "--dry-run" ] || [ "${1:-}" = "-n" ]; then DRY=1; shift; fi
STAGE="${1:-}"
case "${STAGE}" in preflight|train|score|status) ;;
  *) echo "usage: SWEEP=<name> $0 [--dry-run] preflight|train|score|status" >&2; exit 2 ;; esac

MANIFEST="experiments/${SWEEP}_runs.tsv"
CFG_DIR="configs/treevae/${SWEEP}/cmd"
OUT_ROOT="outputs/${SWEEP}"
P="${SWEEP:0:6}"                      # job-name prefix
ACCOUNT="${ACCOUNT:-pi-marlee}"
PARTITION="${PARTITION:-caslake}"
SB=(sbatch --account="${ACCOUNT}" --partition="${PARTITION}")
[ -f "${MANIFEST}" ] || { echo "FATAL: ${MANIFEST} missing" >&2; exit 1; }
N_CFG=$(find "${CFG_DIR}" -maxdepth 1 -name '*.json' | wc -l | tr -d ' ')
N_MAN=$(awk -F'\t' '!/^#/ && $1 != "run_dir"' "${MANIFEST}" | wc -l | tr -d ' ')
[ "${N_CFG}" = "${N_MAN}" ] || { echo "FATAL: ${N_CFG} configs but ${N_MAN} manifest rows" >&2; exit 1; }
if find "${CFG_DIR}" -name '* 2.json' | grep -q .; then
  echo "FATAL: sync-client duplicates under ${CFG_DIR}" >&2; exit 1; fi
rows() { awk -F'\t' '!/^#/ && $1 != "run_dir"' "${MANIFEST}"; }
run() { if [ "${DRY}" = 1 ]; then echo "  $*" >&2; echo DRY; else "$@"; fi; }

if [ "${STAGE}" = status ]; then
  rows | while IFS=$'\t' read -r run _ _ _ _ _ arm; do
    t=0; s=0
    [ -f "${run}/best_model.pt" ] && t=1
    [ -f "${run}/metrics_paper_test.json" ] && [ -f "${run}/metrics_cov_test.json" ] \
      && [ -f "${run}/metrics_mmd_test.json" ] && s=1
    echo "${arm} ${t} ${s}"
  done | awk '{n[$1]++; t[$1]+=$2; s[$1]+=$3} END {
    printf "%-22s %7s %7s %7s\n", "arm", "configs", "trained", "scored";
    for (a in n) printf "%-22s %7d %7d %7d\n", a, n[a], t[a], s[a] }'
  echo "queued/running: train $(squeue -h -u "${USER}" -r -n "${P}tr" 2>/dev/null | wc -l | tr -d ' '), score $(squeue -h -u "${USER}" -r -n "${P}sc,${P}col,${P}agg" 2>/dev/null | wc -l | tr -d ' ')"
  exit 0
fi

if [ "${STAGE}" = preflight ]; then
  if [ -n "${PREFLIGHT:-}" ]; then cells=$(echo "${PREFLIGHT}" | tr ',' ' ')
  else cells="$(ls "${CFG_DIR}" | grep '^s0__' | head -1) $(ls "${CFG_DIR}" | grep '^s0__' | tail -1)"; fi
  for c in ${cells}; do
    c="${c%.json}"
    [ -f "${CFG_DIR}/${c}.json" ] || { echo "FATAL: no ${CFG_DIR}/${c}.json" >&2; exit 1; }
    id=$(run "${SB[@]}" --parsable --time=01:00:00 --mem=16G --job-name="${P}pre" \
           --output="${SWEEP}_preflight_%j.log" --export="ALL,CFG=${CFG_DIR}/${c}.json" \
           experiments/holdout_preflight.sbatch)
    echo "preflight ${c}: job ${id%%;*}"
  done
  echo "then: tail ${SWEEP}_preflight_*.log -- each must end PREFLIGHT OK"
  exit 0
fi

if [ "${STAGE}" = train ]; then
  if [ "$(squeue -h -u "${USER}" -r -n "${P}tr" 2>/dev/null | wc -l)" -gt 0 ] && [ -z "${FORCE:-}" ] && [ "${DRY}" = 0 ]; then
    echo "REFUSING: ${P}tr tasks are still queued/running (FORCE=1 overrides)" >&2; exit 1
  fi
  mkdir -p "configs/treevae/${SWEEP}/_todo"
  LIST="configs/treevae/${SWEEP}/_todo/cmd_$(date +%Y%m%d_%H%M%S).txt"
  rows | while IFS=$'\t' read -r run _ cfg _; do [ -f "${run}/best_model.pt" ] || echo "${cfg}"; done \
    | LC_ALL=C sort > "${LIST}"
  T=$(wc -l < "${LIST}" | tr -d ' ')
  echo "plan: ${T}/${N_MAN} configs to train (list ${LIST}), throttle ${THROTTLE:-96}"
  [ "${DRY}" = 1 ] && rm -f "${LIST}"
  [ "${T}" -gt 0 ] || exit 0
  targs=(); [ -n "${TIME_TRAIN:-}" ] && targs=(--time="${TIME_TRAIN}")
  run "${SB[@]}" ${targs[@]+"${targs[@]}"} --job-name="${P}tr" --output="${SWEEP}_train_%A_%a.log" \
      --array="0-$((T - 1))%${THROTTLE:-96}" \
      --export="ALL,CFGDIR=${CFG_DIR},CFGLIST=${LIST},IDX_OFFSET=0" experiments/depth_rerun_train.sbatch
  exit 0
fi

SHARDS="${SHARDS:-8}"
BASE=(MANIFEST="${MANIFEST}" OUTDIR="${OUT_ROOT}/_scores" MEAN_ROOT="${OUT_ROOT}/_mean"
      AGG_DIR="${OUT_ROOT}/_aggregate")
sub() {   # sub <name> <array> <dependency-or-empty> ENV=...
  local name="$1" array="$2" dep="$3"; shift 3
  local cmd=("${SB[@]}" --parsable --job-name="${name}" --mem=32G --time=08:00:00
             --output="${SWEEP}_${name}_%A_%a.log" --array="${array}")
  [ -n "${dep}" ] && cmd+=(--dependency="afterany:${dep}")
  local out; out=$(run env "${BASE[@]}" "$@" "${cmd[@]}" experiments/holdout_score.sbatch); echo "${out%%;*}"
}
collects=()
j=$(sub "${P}sc" "0-$((SHARDS - 1))" "" MODE=score TAGS= TAIL_TEMP=1.0 TAIL_CUTOFF=0.001)
collects+=("$(sub "${P}col" 0 "${j}" MODE=collect TAGS= TAIL_TEMP=1.0 TAIL_CUTOFF=0.001)")
echo "baseline: score ${j}"
for tag in $(rows | cut -f4 | tr ',' '\n' | grep '^temp_T' | sort -u); do
  t="${tag#temp_T}"; temp="${t%%_c*}"; cut="${t#*_c}"
  j=$(sub "${P}sc" "0-$((SHARDS - 1))" "" MODE=score TAGS="${tag}" TAIL_TEMP="${temp}" TAIL_CUTOFF="${cut}")
  collects+=("$(sub "${P}col" 0 "${j}" MODE=collect TAGS="${tag}" TAIL_TEMP="${temp}" TAIL_CUTOFF="${cut}")")
  echo "${tag}: score ${j}"
done
agg=$(sub "${P}agg" 0 "$(IFS=:; echo "${collects[*]}")" MODE=aggregate TAGS= TAIL_TEMP=1.0 TAIL_CUTOFF=0.001)
echo "aggregate ${agg}; seed means -> ${OUT_ROOT}/_mean/, tables -> ${OUT_ROOT}/_aggregate/"

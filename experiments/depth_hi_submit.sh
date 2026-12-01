#!/usr/bin/env bash
# Train and score the cMD high fixed-depth sweep on RCC Midway3
# (experiments/gen_cmd_depth_hi.py: Table 4's six cells x 4 cMD cohorts x
# N = 1M/10M/50M/100M x seeds 0-4 = 480 runs, held out 70/30 by study).
#
#   ./experiments/depth_hi_submit.sh preflight   # 2 smoke cells at N=100M + a T=0 threshold scoring
#   ./experiments/depth_hi_submit.sh train       # one array over the configs without a best_model.pt
#   ./experiments/depth_hi_submit.sh score       # baseline + one pass per detection cutoff, then aggregate
#   ./experiments/depth_hi_submit.sh status
#   ./experiments/depth_hi_submit.sh --dry-run <stage>
#
# The detection threshold is generation-only (tail_temp T=0, cutoff c=t/N), so
# the threshold arms are SCORING passes over the same checkpoints: one per
# temp_T0_c<c> tag in the manifest. Collect/aggregate run as single tasks
# (--array=0 overrides holdout_score.sbatch's 64-task header).
#
# Environment: ACCOUNT (pi-marlee), PARTITION (caslake), THROTTLE (96),
# SHARDS per scoring pass (8), TIME_TRAIN (override the 3h walltime).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DRY=0
if [ "${1:-}" = "--dry-run" ] || [ "${1:-}" = "-n" ]; then DRY=1; shift; fi
STAGE="${1:-}"
case "${STAGE}" in preflight|train|score|status) ;;
  *) echo "usage: $0 [--dry-run] preflight|train|score|status" >&2; exit 2 ;; esac

MANIFEST=experiments/depth_hi_runs.tsv
CFG_DIR=configs/treevae/depth_hi/cmd
OUT_ROOT=outputs/depth_hi
ACCOUNT="${ACCOUNT:-pi-marlee}"
PARTITION="${PARTITION:-caslake}"
SB=(sbatch --account="${ACCOUNT}" --partition="${PARTITION}")
[ -f "${MANIFEST}" ] || { echo "FATAL: ${MANIFEST} missing -- run gen_cmd_depth_hi.py" >&2; exit 1; }
N_CFG=$(find "${CFG_DIR}" -maxdepth 1 -name '*.json' | wc -l | tr -d ' ')
N_MAN=$(awk -F'\t' '!/^#/ && $1 != "run_dir"' "${MANIFEST}" | wc -l | tr -d ' ')
[ "${N_CFG}" = "${N_MAN}" ] || { echo "FATAL: ${N_CFG} configs but ${N_MAN} manifest rows" >&2; exit 1; }
rows() { awk -F'\t' '!/^#/ && $1 != "run_dir"' "${MANIFEST}"; }
cutoffs() { rows | cut -f4 | tr ',' '\n' | grep '^temp_T0_c' | sort -u | sed 's/^temp_T0_c//'; }
run() { if [ "${DRY}" = 1 ]; then echo "  $*" >&2; echo DRY; else "$@"; fi; }

if [ "${STAGE}" = status ]; then
  rows | while IFS=$'\t' read -r run _ _ tags _ _ arm; do
    t=0; s=0; th=0; nth=0
    [ -f "${run}/best_model.pt" ] && t=1
    [ -f "${run}/metrics_paper_test.json" ] && [ -f "${run}/metrics_cov_test.json" ] \
      && [ -f "${run}/metrics_mmd_test.json" ] && s=1
    for tag in $(echo "${tags}" | tr ',' ' '); do
      case "${tag}" in temp_T0_c*) nth=$((nth + 1)); sfx="_${tag#temp}"
        [ -f "${run}/metrics_paper_test${sfx}.json" ] && [ -f "${run}/metrics_cov_test${sfx}.json" ] \
          && [ -f "${run}/metrics_mmd_test${sfx}.json" ] && th=$((th + 1)) ;; esac
    done
    echo "${arm} ${t} ${s} ${th} ${nth}"
  done | awk '{n[$1]++; t[$1]+=$2; s[$1]+=$3; th[$1]+=$4; nth[$1]+=$5} END {
    printf "%-6s %7s %7s %9s %16s\n", "arm", "configs", "trained", "scored", "threshold-scored";
    for (a in n) printf "%-6s %7d %7d %9d %10d/%-5d\n", a, n[a], t[a], s[a], th[a], nth[a] }'
  echo "queued/running: train $(squeue -h -u "${USER}" -r -n depthhi 2>/dev/null | wc -l | tr -d ' '), score $(squeue -h -u "${USER}" -r -n dhisc,dhicol,dhiagg 2>/dev/null | wc -l | tr -d ' ')"
  exit 0
fi

if [ "${STAGE}" = preflight ]; then
  ids=()
  for cell in combined4_ltn_glasso1_uzmhattn_N100m combined4_plntree_lowrank_uzmhattn_N100m; do
    cfg="${CFG_DIR}/s0__${cell}.json"
    id=$(run "${SB[@]}" --parsable --time=01:00:00 --mem=16G --job-name=dhipre \
           --output="depth_hi_preflight_%j.log" --export="ALL,CFG=${cfg}" \
           experiments/holdout_preflight.sbatch)
    echo "preflight ${cell}: job ${id}"; ids+=("${id%%;*}")
  done
  # The same two smoke runs scored with the hard threshold t=1000 reads at N=1e8 (c=1e-5).
  smoke="outputs/_smoke_holdout/s0__combined4_ltn_glasso1_uzmhattn_N100m outputs/_smoke_holdout/s0__combined4_plntree_lowrank_uzmhattn_N100m"
  wrap="set -e; for d in ${smoke}; do for s in evaluate_paper_metrics evaluate_cov_frobenius evaluate_mmd; do o=--out-dir; [ \$s = evaluate_paper_metrics ] && o=--out-csv; a=\$d; [ \$s = evaluate_paper_metrics ] && a=\$d/_paper_T0.csv; REQUIRE='torch, pandas, sklearn' bash experiments/py.sh experiments/\$s.py --run-dir \$d --require-holdout --min-batch-n 15 --tail-temp 0 --tail-cutoff 1e-05 \$o \$a; done; ls \$d/metrics_*_test_T0_c1e-05.json; done; echo THRESHOLD PREFLIGHT OK"
  dep=$(IFS=:; echo "${ids[*]}")
  id=$(run "${SB[@]}" --parsable --time=01:00:00 --mem=16G --cpus-per-task=4 --job-name=dhipre \
         --dependency="afterok:${dep}" --output="depth_hi_preflight_threshold_%j.log" --wrap "${wrap}")
  echo "threshold scoring after both: job ${id%%;*}"
  echo "then: tail depth_hi_preflight_*.log -- each must end PREFLIGHT OK / THRESHOLD PREFLIGHT OK"
  exit 0
fi

if [ "${STAGE}" = train ]; then
  if [ "$(squeue -h -u "${USER}" -r -n depthhi 2>/dev/null | wc -l)" -gt 0 ] && [ -z "${FORCE:-}" ] && [ "${DRY}" = 0 ]; then
    echo "REFUSING: depthhi tasks are still queued/running (FORCE=1 overrides)" >&2; exit 1
  fi
  mkdir -p configs/treevae/depth_hi/_todo
  LIST="configs/treevae/depth_hi/_todo/cmd_$(date +%Y%m%d_%H%M%S).txt"
  rows | while IFS=$'\t' read -r run _ cfg _; do [ -f "${run}/best_model.pt" ] || echo "${cfg}"; done \
    | LC_ALL=C sort > "${LIST}"
  T=$(wc -l < "${LIST}" | tr -d ' ')
  echo "plan: ${T}/${N_MAN} configs to train (list ${LIST}), throttle ${THROTTLE:-96}"
  [ "${T}" -gt 0 ] || exit 0
  targs=(); [ -n "${TIME_TRAIN:-}" ] && targs=(--time="${TIME_TRAIN}")
  run "${SB[@]}" ${targs[@]+"${targs[@]}"} --job-name=depthhi --output="depth_hi_train_%A_%a.log" \
      --array="0-$((T - 1))%${THROTTLE:-96}" \
      --export="ALL,CFGDIR=${CFG_DIR},CFGLIST=${LIST},IDX_OFFSET=0" experiments/depth_rerun_train.sbatch
  exit 0
fi

# ── score: baseline pass + one pass per detection cutoff, then one aggregate ──
SHARDS="${SHARDS:-8}"
BASE=(MANIFEST="${MANIFEST}" OUTDIR="${OUT_ROOT}/_scores" MEAN_ROOT="${OUT_ROOT}/_mean"
      AGG_DIR="${OUT_ROOT}/_aggregate")
sub() {   # sub <name> <array> <dependency-or-empty> ENV=...
  local name="$1" array="$2" dep="$3"; shift 3
  local cmd=("${SB[@]}" --parsable --job-name="${name}" --mem=32G --time=08:00:00
             --output="depth_hi_${name}_%A_%a.log" --array="${array}")
  [ -n "${dep}" ] && cmd+=(--dependency="afterany:${dep}")
  local out; out=$(run env "${BASE[@]}" "$@" "${cmd[@]}" experiments/holdout_score.sbatch); echo "${out%%;*}"
}
collects=()
j=$(sub dhisc "0-$((SHARDS - 1))" "" MODE=score TAGS= TAIL_TEMP=1.0 TAIL_CUTOFF=0.001)
collects+=("$(sub dhicol 0 "${j}" MODE=collect TAGS= TAIL_TEMP=1.0 TAIL_CUTOFF=0.001)")
echo "baseline (no threshold): score ${j}"
for c in $(cutoffs); do
  j=$(sub dhisc "0-$((SHARDS - 1))" "" MODE=score TAGS="temp_T0_c${c}" TAIL_TEMP=0 TAIL_CUTOFF="${c}")
  collects+=("$(sub dhicol 0 "${j}" MODE=collect TAGS="temp_T0_c${c}" TAIL_TEMP=0 TAIL_CUTOFF="${c}")")
  echo "threshold c=${c}: score ${j}"
done
agg=$(sub dhiagg 0 "$(IFS=:; echo "${collects[*]}")" MODE=aggregate TAGS= TAIL_TEMP=1.0 TAIL_CUTOFF=0.001)
echo "aggregate ${agg} after all collects; seed means -> ${OUT_ROOT}/_mean/, tables -> ${OUT_ROOT}/_aggregate/"

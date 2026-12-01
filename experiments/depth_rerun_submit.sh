#!/usr/bin/env bash
# Train and score the cMD root-count re-run on RCC Midway3
# (experiments/gen_cmd_depth_rerun.py: 404 cMD runs x 4 depth arms x seeds,
# held out 70/30 by study).
#
# Run from the repo root ON MIDWAY3, after syncing code + configs + data:
#
#   ./experiments/depth_rerun_submit.sh preflight   # 2 smoke tasks
#   nohup ./experiments/depth_rerun_submit.sh train > depth_train_feeder.log 2>&1 &
#   ./experiments/depth_rerun_submit.sh score       # shards -> collect -> aggregate
#   ./experiments/depth_rerun_submit.sh status                      # trained / scored per arm
#   ./experiments/depth_rerun_submit.sh --dry-run train             # print, submit nothing
#
# Environment:
#   ACCOUNT    SLURM account (default pi-marlee; you also have pi-congm)
#   PARTITION  default caslake (CPU nodes; training is CPU)
#   CHUNK      configs per array chunk (default 200; array indices stay 0..CHUNK-1,
#              the offset travels as IDX_OFFSET, so MaxArraySize never binds)
#   THROTTLE   concurrent tasks per chunk (default 48); at most 2 chunks in flight
#   LIMIT      cap on ALL your queued+running jobs before another chunk goes in (400)
#   SHARDS     scoring shards (default 32)
#   TIME_TRAIN override the 3h training walltime, e.g. a last pass over timeouts
#
# train only ever submits configs whose best_model.pt does not exist yet, so a
# rerun picks up what is missing -- but NOT while depthrr tasks are still queued
# (a pending cell would be trained twice into one out_dir); FORCE=1 overrides.
# score may run before training finishes: the scorers skip untrained runs and
# skip runs already scored, so rerunning it is incremental.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DRY=0
if [ "${1:-}" = "--dry-run" ] || [ "${1:-}" = "-n" ]; then DRY=1; shift; fi
STAGE="${1:-}"
case "${STAGE}" in preflight|train|score|status) ;;
  *) echo "usage: $0 [--dry-run] preflight|train|score|status" >&2; exit 2 ;; esac

MANIFEST=experiments/depth_rerun_runs.tsv
CFG_DIR=configs/treevae/depth_rerun/cmd
OUT_ROOT=outputs/depth_rerun
PARTITION="${PARTITION:-caslake}"
[ -f "${MANIFEST}" ] || { echo "FATAL: ${MANIFEST} missing -- run gen_cmd_depth_rerun.py locally and sync" >&2; exit 1; }
if find "${CFG_DIR}" -name '* 2.json' 2>/dev/null | grep -q .; then
  echo "FATAL: sync-client duplicates under ${CFG_DIR}: find ${CFG_DIR} -name '* 2.json' -delete" >&2
  exit 1
fi
N_CFG=$(find "${CFG_DIR}" -maxdepth 1 -name '*.json' | wc -l | tr -d ' ')
N_MAN=$(awk -F'\t' '!/^#/ && $1 != "run_dir"' "${MANIFEST}" | wc -l | tr -d ' ')
if [ "${N_CFG}" != "${N_MAN}" ]; then
  echo "FATAL: ${N_CFG} configs under ${CFG_DIR} but ${N_MAN} manifest rows -- regenerate and resync" >&2
  exit 1
fi

if [ "${STAGE}" = status ]; then
  awk -F'\t' '!/^#/ && $1 != "run_dir" {print $1 "\t" $7}' "${MANIFEST}" | \
  while IFS=$'\t' read -r run arm; do
    t=0; s=0
    [ -f "${run}/best_model.pt" ] && t=1
    [ -f "${run}/metrics_paper_test.json" ] && [ -f "${run}/metrics_cov_test.json" ] \
      && [ -f "${run}/metrics_mmd_test.json" ] && s=1
    echo "${arm} ${t} ${s}"
  done | awk '{n[$1]++; t[$1]+=$2; s[$1]+=$3} END {
    printf "%-12s %8s %8s %8s\n", "arm", "configs", "trained", "scored";
    for (a in n) printf "%-12s %8d %8d %8d\n", a, n[a], t[a], s[a] }'
  echo "queued/running: train $(squeue -h -u "${USER}" -r -n depthrr 2>/dev/null | wc -l | tr -d ' '), score $(squeue -h -u "${USER}" -r -n depthsc,depthcol,depthagg 2>/dev/null | wc -l | tr -d ' ')"
  exit 0
fi

ACCOUNT="${ACCOUNT:-pi-marlee}"   # yours: pi-marlee, pi-congm (sacctmgr show assoc user=$USER format=account)
SB=(sbatch --account="${ACCOUNT}" --partition="${PARTITION}")

# ── preflight: one DM and one PLN cell, 2 epochs, all three test-set scorers ─
if [ "${STAGE}" = preflight ]; then
  picks=$(ls "${CFG_DIR}" | grep -E '^s0__nreads1k__sec331_100k__combined4_dm_uzmhattn\.json$|^s0__pois_batch__sec331_100k__combined4_pln_diag_uzmhattn\.json$' || true)
  [ -n "${picks}" ] || picks=$(ls "${CFG_DIR}" | grep '^s0__' | head -2)
  for f in ${picks}; do
    cmd=("${SB[@]}" --time=01:00:00 --mem=16G --job-name=depthpre
         --output="depth_rerun_preflight_%j.log" --export="ALL,CFG=${CFG_DIR}/${f}"
         experiments/holdout_preflight.sbatch)
    echo "${cmd[*]}"
    [ "${DRY}" = 1 ] || "${cmd[@]}"
  done
  echo "then: tail depth_rerun_preflight_*.log -- each must end with the three test scores"
  exit 0
fi

# ── train: chunked feeder over the configs still without a best_model.pt ────
if [ "${STAGE}" = train ]; then
  CHUNK="${CHUNK:-200}"; THROTTLE="${THROTTLE:-48}"; LIMIT="${LIMIT:-400}"
  POLL="${POLL:-120}"; PAUSE="${SUBMIT_PAUSE:-5}"
  queued()  { squeue -h -u "${USER}" -t pending,running -r 2>/dev/null | wc -l | tr -d ' '; }
  queuedrr() { squeue -h -u "${USER}" -t pending,running -r -n depthrr 2>/dev/null | wc -l | tr -d ' '; }
  if [ "$(queuedrr)" -gt 0 ] && [ -z "${FORCE:-}" ] && [ "${DRY}" = 0 ]; then
    echo "REFUSING: depthrr tasks are still queued/running; a cell is skipped only once" >&2
    echo "  its best_model.pt exists, so resubmitting now would train pending cells twice." >&2
    echo "  Wait for 'squeue -u \$USER -n depthrr' to empty, or FORCE=1." >&2
    exit 1
  fi
  STAMP=$(date +%Y%m%d_%H%M%S)
  TODO_DIR=configs/treevae/depth_rerun/_todo
  LIST="${TODO_DIR}/cmd_${STAMP}.txt"
  todo() {   # seed-major (config names start s<seed>__), so seed 0 finishes first
    awk -F'\t' '!/^#/ && $1 != "run_dir" {print $1 "\t" $3}' "${MANIFEST}" | \
    while IFS=$'\t' read -r run cfg; do [ -f "${run}/best_model.pt" ] || echo "${cfg}"; done | LC_ALL=C sort
  }
  if [ "${DRY}" = 1 ]; then
    T=$(todo | wc -l | tr -d ' ')
    echo "plan: ${T}/${N_MAN} configs still to train; chunks of ${CHUNK} (%${THROTTLE}), <=2 in flight; queue limit ${LIMIT}; partition ${PARTITION}"
    echo "dry run: nothing submitted"; exit 0
  fi
  mkdir -p "${TODO_DIR}"; todo > "${LIST}"; T=$(wc -l < "${LIST}" | tr -d ' ')
  echo "plan: ${T}/${N_MAN} configs still to train (list ${LIST}); chunks of ${CHUNK} (%${THROTTLE}); partition ${PARTITION}"
  targs=(); [ -n "${TIME_TRAIN:-}" ] && targs=(--time="${TIME_TRAIN}")
  next=0
  while [ "${next}" -lt "${T}" ]; do
    last=$((next + CHUNK - 1)); [ "${last}" -ge "${T}" ] && last=$((T - 1))
    want=$((last - next + 1))
    if [ "$(queuedrr)" -le "${CHUNK}" ] && [ $(( $(queued) + want )) -le "${LIMIT}" ]; then
      if "${SB[@]}" ${targs[@]+"${targs[@]}"} --array="0-$((want - 1))%${THROTTLE}" \
           --export="ALL,CFGLIST=${LIST},IDX_OFFSET=${next}" experiments/depth_rerun_train.sbatch; then
        echo "$(date +%H:%M:%S)  queued list entries ${next}-${last} of ${T}"
        next=$((last + 1)); sleep "${PAUSE}"; continue
      fi
      echo "$(date +%H:%M:%S)  sbatch failed for ${next}-${last}; retrying" >&2
    fi
    sleep "${POLL}"
  done
  echo "$(date +%H:%M:%S)  all ${T} training tasks queued"
  exit 0
fi

# ── score: shards, then collect, then the seed means ──────────────────────────
SHARDS="${SHARDS:-32}"
ENVS=(MANIFEST="${MANIFEST}" OUTDIR="${OUT_ROOT}/_scores" MEAN_ROOT="${OUT_ROOT}/_mean"
      AGG_DIR="${OUT_ROOT}/_aggregate" TAGS= TAIL_TEMP=1.0 TAIL_CUTOFF=0.001)
submit() {   # submit <job-name> <array-or-empty> <dependency-or-empty> MODE=...
  local name="$1" array="$2" dep="$3"; shift 3
  local cmd=("${SB[@]}" --parsable --job-name="${name}" --mem=32G --time=08:00:00
             --output="depth_rerun_${name}_%A_%a.log")
  [ -n "${array}" ] && cmd+=(--array="${array}")
  [ -n "${dep}" ] && cmd+=(--dependency="afterany:${dep}")
  cmd+=(experiments/holdout_score.sbatch)
  if [ "${DRY}" = 1 ]; then echo "  ${ENVS[*]} $* ${cmd[*]}" >&2; echo DRY; return; fi
  local out; out=$(env "${ENVS[@]}" "$@" "${cmd[@]}"); echo "${out%%;*}"
}
j1=$(submit depthsc "0-$((SHARDS - 1))" "" MODE=score)
j2=$(submit depthcol "" "${j1}" MODE=collect)
j3=$(submit depthagg "" "${j2}" MODE=aggregate)
echo "score ${j1} -> collect ${j2} -> aggregate ${j3}"
echo "seed means land in ${OUT_ROOT}/_mean/; pull back with rsync of ${OUT_ROOT}"

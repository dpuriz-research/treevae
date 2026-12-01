#!/usr/bin/env bash
# Train and score the held-out replicates on DSI. Run from the repo root on the
# login node, after generating the configs locally and ./sync_to_dsi.sh:
#
#   $PY experiments/gen_holdout_configs.py          # laptop: configs + manifest
#   ./sync_to_dsi.sh
#   ssh dpurizhansky@login.ds.uchicago.edu && cd ~/microbiome
#   ./experiments/holdout_submit.sh preflight      # 2 short jobs; check both logs
#   ./experiments/holdout_submit.sh --dry-run train
#   nohup ./experiments/holdout_submit.sh train > holdout_submit.log 2>&1 &
#   ...when training is done (or to score what has finished so far):
#   ./experiments/holdout_submit.sh score
#   ./sync_from_dsi.sh --root outputs/holdout --scores-only     # laptop
#   $PY experiments/holdout_aggregate.py                        # laptop (idempotent)
#   $PY experiments/render_current_ch3_tables.py --holdout      # laptop
#
# preflight  one real-depth cMD config and one observed-depth HMC VampPrior
#         config, each trained 2 epochs and scored by all three scorers into
#         outputs/_smoke_holdout/ (experiments/holdout_preflight.sbatch). Both
#         logs should end in PREFLIGHT OK before anything else is submitted.
# train   both loaders' arrays, fed in chunks by ONE loop under the QOS submit
#         limit, HMC (the long pole) first so it never waits behind 3,220 cMD
#         tasks; at most ~8 HMC and ~16 cMD tasks run at once. This BLOCKS
#         until the last chunk is queued, hence nohup. Cells already trained are skipped, so rerunning it is how
#         failed or timed-out cells are picked up -- but ONLY once no hold* job
#         is queued or running: the skip test is best_model.pt, which a cell
#         only has when it FINISHES, so a rerun while tasks are pending would
#         queue a second copy of each, training into the same out_dir. The
#         stage refuses in that case (FORCE=1 overrides).
#         ONLY=cmd (or ONLY=hmc) trains just that loader's untrained cells;
#         the other loader's are left alone. TIME_CMD / TIME_HMC override the
#         walltime, e.g. a last pass over timeouts:
#           ONLY=cmd TIME_CMD=06:00:00 nohup ./experiments/holdout_submit.sh train > holdout_submit3.log 2>&1 &
# score   one baseline array (64 shards) + one 16-shard array per tail
#         temperature setting the thesis shows, then an afterany aggregate job.
#         Already-scored runs are reused and untrained ones are skipped (listed
#         as "not trained yet" at the end of each log), so rerunning it once
#         more runs finish scores only those.
#
# Nothing here writes outside outputs/holdout/ and configs/treevae/holdout/.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DRY=0
if [ "${1:-}" = "--dry-run" ] || [ "${1:-}" = "-n" ]; then DRY=1; shift; fi
STAGE="${1:-}"
case "${STAGE}" in preflight|train|score) ;;
  *) echo "usage: $0 [--dry-run] preflight|train|score" >&2; exit 2 ;; esac

MANIFEST="${MANIFEST:-experiments/holdout_runs.tsv}"
CFG_ROOT=configs/treevae/holdout
[ -f "${MANIFEST}" ] || { echo "FATAL: ${MANIFEST} missing -- run gen_holdout_configs.py and sync" >&2; exit 1; }
if find "${CFG_ROOT}" -name '* 2.json' 2>/dev/null | grep -q .; then
  echo "FATAL: sync-client duplicates under ${CFG_ROOT}:" >&2
  echo "  find ${CFG_ROOT} -name '* 2.json' -delete" >&2
  exit 1
fi

n_cfg() { find "${CFG_ROOT}/$1" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' '; }
N_CMD=$(n_cfg cmd); N_HMC=$(n_cfg hmc)
N_MAN=$(grep -vc '^#\|^run_dir' "${MANIFEST}" || true)
echo "configs: ${N_CMD} cmd + ${N_HMC} hmc; manifest rows: ${N_MAN}"
if [ "$((N_CMD + N_HMC))" != "${N_MAN}" ]; then
  echo "FATAL: config count != manifest rows; regenerate both together and resync" >&2
  exit 1
fi

trained=0; scored=0
while IFS=$'\t' read -r run_dir _b _c _t _s _src; do
  case "${run_dir}" in ""|"#"*|run_dir) continue ;; esac
  [ -f "${run_dir}/best_model.pt" ] && trained=$((trained + 1))
  [ -f "${run_dir}/metrics_paper_test.json" ] && scored=$((scored + 1))
done < "${MANIFEST}"
echo "status: ${trained}/${N_MAN} trained, ${scored}/${N_MAN} scored (baseline paper metrics)"

if [ "${STAGE}" = preflight ]; then
  for cfg in ${CFG_ROOT}/cmd/s0__sec331_100k_raref__combined4_pln_lowrank_uzmhattn_raref10pct.json \
             ${CFG_ROOT}/hmc/s0__sec331_100k_latent__hmc_qc_dm_vamp.json; do
    [ -f "${cfg}" ] || { echo "FATAL: preflight config ${cfg} missing" >&2; exit 1; }
    if [ "${DRY}" = 1 ]; then
      echo "CFG=${cfg} sbatch experiments/holdout_preflight.sbatch"
    else
      CFG="${cfg}" sbatch experiments/holdout_preflight.sbatch
    fi
  done
  exit 0
fi

if [ "${STAGE}" = train ]; then
  # ONE feeder for both loaders. Every pending array task counts against the
  # QOS submit limit, so the arrays go in as chunks, each its own array job with
  # its own %throttle. Each loader keeps at most TWO chunks in flight, so its
  # concurrency is <= 2 x throttle: HMC 2 x 4 = 8 and cMD 2 x 8 = 16, the
  # sweeps' usual %8 / %16. While one chunk drains its tail, the other runs
  # full. HMC (the long pole) is offered a slot first on every pass, and the
  # total queue -- every job of yours, not just these -- stays <= LIMIT.
  LIMIT="${LIMIT:-190}"; POLL="${POLL:-120}"; PAUSE="${SUBMIT_PAUSE:-5}"
  CH_HMC="${CHUNK_HMC:-40}"; TH_HMC="${THROTTLE_HMC:-4}"
  CH_CMD="${CHUNK_CMD:-50}"; TH_CMD="${THROTTLE_CMD:-8}"
  if [ $((2 * CH_HMC + 2 * CH_CMD)) -gt "${LIMIT}" ]; then
    echo "FATAL: 2*CHUNK_HMC + 2*CHUNK_CMD exceeds LIMIT=${LIMIT}" >&2; exit 1
  fi
  queued()   { squeue -h -u "${USER}" -t pending,running -r 2>/dev/null | wc -l | tr -d ' '; }
  queued_n() { squeue -h -u "${USER}" -t pending,running -r -n "$1" 2>/dev/null | wc -l | tr -d ' '; }

  ONLY="${ONLY:-}"
  case "${ONLY}" in ""|cmd|hmc) ;;
    *) echo "FATAL: ONLY must be cmd or hmc (or unset for both), not '${ONLY}'" >&2; exit 2 ;; esac
  # The double-submit hazard is per loader: with ONLY set, only that loader's
  # queued tasks matter, so an ONLY=cmd and an ONLY=hmc pass can run side by side.
  GUARD=$([ -n "${ONLY}" ] && echo "hold${ONLY}" || echo "holdcmd,holdhmc")
  active=$(queued_n "${GUARD}")
  if [ "${active}" -gt 0 ] && [ -z "${FORCE:-}" ]; then
    echo "REFUSING: ${active} ${GUARD} tasks are still queued or running." >&2
    echo "  A cell is skipped only once its best_model.pt exists, so resubmitting now" >&2
    echo "  would train every pending cell twice into the same out_dir. Wait until" >&2
    echo "  'squeue -u \$USER -n ${GUARD}' is empty (and no other" >&2
    echo "  holdout_submit.sh train is running), then rerun. FORCE=1 overrides." >&2
    exit 1
  fi
  # Only the cells still WITHOUT a best_model.pt are submitted, from a list
  # written once for this submission (gold.sbatch's CFGLIST). Chunks are arrays
  # 0..chunk-1 carrying IDX_OFFSET, because SLURM rejects array indices at or
  # above MaxArraySize -- the 2026-10-24 stall at "1000-1049".
  todo_of() {   # todo_of <kind>: configs of that loader still untrained, seed-major
    awk -F'\t' -v k="${CFG_ROOT}/$1/" '!/^#/ && $1 != "run_dir" && index($3, k) == 1 {print $1 "\t" $3}' \
        "${MANIFEST}" | while IFS=$'\t' read -r run cfg; do
      [ -f "${run}/best_model.pt" ] || echo "${cfg}"
    done | LC_ALL=C sort
  }
  todo_for() {  # todo_for <kind>: todo_of, or nothing when ONLY names the other loader
    if [ -z "${ONLY}" ] || [ "${ONLY}" = "$1" ]; then todo_of "$1"; fi
  }
  if [ -n "${ONLY}" ]; then echo "ONLY=${ONLY}: the other loader's cells are not submitted"; fi
  STAMP=$(date +%Y%m%d_%H%M%S)
  TODO_DIR=configs/treevae/holdout/_todo
  LIST_HMC="${TODO_DIR}/hmc_${STAMP}.txt"; LIST_CMD="${TODO_DIR}/cmd_${STAMP}.txt"
  if [ "${DRY}" = 1 ]; then
    T_HMC=$(todo_for hmc | wc -l | tr -d ' '); T_CMD=$(todo_for cmd | wc -l | tr -d ' ')
  else
    mkdir -p "${TODO_DIR}"
    todo_for hmc > "${LIST_HMC}"; todo_for cmd > "${LIST_CMD}"
    T_HMC=$(wc -l < "${LIST_HMC}" | tr -d ' '); T_CMD=$(wc -l < "${LIST_CMD}" | tr -d ' ')
  fi
  echo "plan: still to train hmc ${T_HMC}/${N_HMC}, cmd ${T_CMD}/${N_CMD};" \
       "chunks of ${CH_HMC} (%${TH_HMC}) / ${CH_CMD} (%${TH_CMD}), <=2 in flight each; queue limit ${LIMIT}"
  if [ "${DRY}" = 1 ]; then echo "dry run: nothing submitted"; exit 0; fi
  echo "lists: ${LIST_HMC} ${LIST_CMD}"

  next_hmc=0; next_cmd=0
  while [ "${next_hmc}" -lt "${T_HMC}" ] || [ "${next_cmd}" -lt "${T_CMD}" ]; do
    sent=0
    for kind in hmc cmd; do
      if [ "${kind}" = hmc ]; then n=${T_HMC}; next=${next_hmc}; ch=${CH_HMC}; th=${TH_HMC}; list=${LIST_HMC}
      else n=${T_CMD}; next=${next_cmd}; ch=${CH_CMD}; th=${TH_CMD}; list=${LIST_CMD}; fi
      [ "${next}" -lt "${n}" ] || continue
      last=$((next + ch - 1)); [ "${last}" -ge "${n}" ] && last=$((n - 1))
      want=$((last - next + 1))
      [ "$(queued_n "hold${kind}")" -le "${ch}" ] || continue      # <= 2 chunks in flight
      [ $(( $(queued) + want )) -le "${LIMIT}" ] || continue
      # TIME_HMC / TIME_CMD override the header walltime, e.g. a final pass
      # over cells that timed out at 6h: TIME_HMC=10:00:00 ... train
      tl=$([ "${kind}" = hmc ] && echo "${TIME_HMC:-}" || echo "${TIME_CMD:-}")
      targs=(); [ -n "${tl}" ] && targs=(--time="${tl}")
      if sbatch --array="0-$((want - 1))%${th}" ${targs[@]+"${targs[@]}"} \
                --export="ALL,CFGLIST=${list},IDX_OFFSET=${next}" \
                "experiments/holdout_train_${kind}.sbatch"; then
        echo "$(date +%H:%M:%S)  ${kind}: queued list entries ${next}-${last} of ${n} (%${th})"
        if [ "${kind}" = hmc ]; then next_hmc=$((last + 1)); else next_cmd=$((last + 1)); fi
        sent=1
        sleep "${PAUSE}"          # let squeue see the new tasks before the next check
      else
        echo "$(date +%H:%M:%S)  ${kind}: sbatch failed for ${next}-${last}; retrying later" >&2
      fi
    done
    [ "${sent}" = 1 ] || sleep "${POLL}"
  done
  echo "$(date +%H:%M:%S)  all training chunks queued"
  exit 0
fi

# ── score ────────────────────────────────────────────────────────────────────
submit() {   # submit <name> <array> <dependency-or-empty> VAR=VALUE...
  local name="$1" array="$2" dep="$3"; shift 3
  local cmd=(sbatch --parsable --job-name="${name}" --output="holdout_${name}_%A_%a.log")
  [ -n "${array}" ] && cmd+=(--array="${array}")
  [ -n "${dep}" ] && cmd+=(--dependency="afterany:${dep}")
  cmd+=(experiments/holdout_score.sbatch)
  if [ "${DRY}" = 1 ]; then
    echo "  $* ${cmd[*]}" >&2; echo "DRY"
  else
    local out; out=$(env "$@" "${cmd[@]}")
    echo "${out%%;*}"
  fi
}

jobs=()
jobs+=("$(submit hscore "0-63" "" MODE=score TAGS= TAIL_TEMP=1.0 TAIL_CUTOFF=0.001)")
for arm in "0.5 0.001" "0.3 0.001" "0.5 0.01" "0.3 0.01"; do
  set -- ${arm}
  jobs+=("$(submit "hscore_T$1_c$2" "0-15" "" MODE=score TAGS="temp_T$1_c$2" \
                   TAIL_TEMP="$1" TAIL_CUTOFF="$2")")
done
dep=$(IFS=:; echo "${jobs[*]}")
agg=$(submit hscore_aggregate "" "${dep}" MODE=aggregate)
if [ "${DRY}" = 1 ]; then
  echo "dry run: nothing submitted"
else
  echo "submitted scoring arrays ${jobs[*]} and aggregate job ${agg}"
fi

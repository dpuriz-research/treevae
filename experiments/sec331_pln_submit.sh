#!/usr/bin/env bash
# Submit the 2026-09-08 re-sweep to DSI in one go. Four things happen here, and
# only two of them are training:
#
#   A. RESCORE the existing sweep        outputs/sec331, 8 shards, no dependency
#      MANDATORY, not optional. The metric set changed on 2026-09-08 (Shannon
#      and Aitchison removed, richness RMSE added), so every metrics_paper.json
#      already on disk is a different, now-unproducible schema. Any table that
#      mixes a pre- and post-change score is wrong. This costs no GPU: it is
#      inference over checkpoints that already exist.
#
#   B. TRAIN the PLN re-sweep            95 configs (the full axes A+B matrix)
#      src/treevae/pln.py was rewritten to the paper-faithful PLNVAE/PLNTreeVAE,
#      so every trained pln/plntree cell is a different model from what its
#      config now names. These write to outputs/sec331_pln, NOT over the 110
#      existing run dirs, whose numbers thesis.tex tables 1-11 still cite.
#
#   C. SCORE the PLN re-sweep            outputs/sec331_pln, held on B
#
#   D. TEMPERATURE arms                  4 settings x both run roots
#      Tail-only temperature (treevae.tail_temp) is a GENERATION-time transform
#      that the likelihood never sees, so this needs NO retraining: the same
#      checkpoints are re-scored at each setting. Each arm writes its own
#      metrics_paper_T<t>_c<c>.json and its own scoreboard CSV, so arms cannot
#      overwrite each other or the baseline.
#
# Grid: T in {0.3, 0.5} x c in {0.001, 0.01} -- the settings the 2026-09-08
# calibration actually selected per cohort (combined4 chose 0.3/0.01, the other
# four 0.3/0.001, hmc_qc 0.5/0.001).
#
# Usage, from the repo root on the LOGIN node after ./sync_to_dsi.sh:
#   ./experiments/sec331_pln_submit.sh                 # everything
#   ./experiments/sec331_pln_submit.sh --dry-run       # print sbatch lines only
#   ./experiments/sec331_pln_submit.sh --rescore-only  # just A (the mandatory bit)
#   ./experiments/sec331_pln_submit.sh --no-temp       # skip D
#   ./experiments/sec331_pln_submit.sh --train-only    # just B
#   ./experiments/sec331_pln_submit.sh --score-only    # just C (no dependency)
#   ./experiments/sec331_pln_submit.sh --temp-only     # just D (no dependency)
#
# QOS LIMIT. This submits ~19 arrays totalling ~300 ARRAY TASKS, and DSI's
# QOSMaxSubmitJobPerUserLimit counts tasks, not arrays -- so a full run can die
# partway through with "Job violates accounting/QOS policy". Nothing already
# submitted is harmed; the tail simply never lands. The temperature arms (D) are
# deliberately submitted LAST because they are the cheapest to redo: they are
# pure re-scoring with no dependency on anything, so `--temp-only` picks them up
# once the training arrays have drained. Check your limit with:
#   sacctmgr show qos format=Name,MaxSubmitJobsPU,MaxJobsPU
#
# Temperature arms default to the PINNED decoder (--name-filter uzmhattn) rather
# than every cell, which is the "across mhattn decoder" the sweep was specified
# at and keeps D to ~1/3 the run list. Override with TEMP_FILTER= for all cells.
#
# Pull results back with BOTH roots (--root is required; the default is
# outputs/gold):
#   ./sync_from_dsi.sh --root outputs/sec331     --slim
#   ./sync_from_dsi.sh --root outputs/sec331_pln --slim
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

DRY=0; DO_RESCORE=1; DO_TRAIN=1; DO_SCORE=1; DO_TEMP=1
CONCURRENCY="${CONCURRENCY:-16}"
TEMP_FILTER="${TEMP_FILTER-uzmhattn}"
TEMPS="${TEMPS:-0.3 0.5}"
CUTOFFS="${CUTOFFS:-0.001 0.01}"

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run|-n)   DRY=1 ;;
    --rescore-only) DO_TRAIN=0; DO_SCORE=0; DO_TEMP=0 ;;
    --train-only)   DO_RESCORE=0; DO_SCORE=0; DO_TEMP=0 ;;
    --score-only)   DO_RESCORE=0; DO_TRAIN=0; DO_TEMP=0 ;;
    --temp-only)    DO_RESCORE=0; DO_TRAIN=0; DO_SCORE=0 ;;
    --no-temp)      DO_TEMP=0 ;;
    --no-rescore)   DO_RESCORE=0 ;;
    -h|--help)      sed -n '2,45p' "$0"; exit 0 ;;
    *) echo "sec331_pln_submit: unknown option '$1' (try --help)" >&2; exit 2 ;;
  esac
  shift
done

count_cfgs() { find "$1" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' '; }

MAIN_CMD="configs/treevae/sec331_pln/cmd";       MAIN_HMC="configs/treevae/sec331_pln/hmc"
ROOT_CMD="configs/treevae/sec331_rootdepth/cmd";  ROOT_HMC="configs/treevae/sec331_rootdepth/hmc"

if [ "${DO_TRAIN}" = "1" ]; then
  for d in "${MAIN_CMD}" "${MAIN_HMC}" "${ROOT_CMD}" "${ROOT_HMC}"; do
    if [ "$(count_cfgs "$d")" = "0" ]; then
      echo "FATAL: no configs in $d." >&2
      echo "       Generate them first (locally, then ./sync_to_dsi.sh):" >&2
      echo "         python experiments/gen_sec331_configs.py --stage main \\" >&2
      echo "           --families pln,plntree --out-root configs/treevae/sec331_pln \\" >&2
      echo "           --run-root outputs/sec331_pln" >&2
      echo "         python experiments/gen_sec331_configs.py --stage rootdepth \\" >&2
      echo "           --out-root configs/treevae/sec331_rootdepth --run-root outputs/sec331_rootdepth" >&2
      exit 1
    fi
  done
  # A sync-client duplicate ("<name> 2.json") carries the ORIGINAL out_dir, so
  # two array tasks train different models into one directory and the last
  # writer wins with nothing in the logs. Same guard as sec331_submit.sh.
  DUPES=$(find "${MAIN_CMD}" "${MAIN_HMC}" "${ROOT_CMD}" "${ROOT_HMC}" -name '* *.json' 2>/dev/null | head -5)
  if [ -n "${DUPES}" ]; then
    echo "FATAL: config filenames with spaces (sync-client duplicates?):" >&2
    echo "${DUPES}" | sed 's/^/  /' >&2
    exit 1
  fi
fi

# Env for the next submit() call, as an array of NAME=VALUE. Passed through the
# ENVIRONMENT (sbatch defaults to --export=ALL) rather than through
# `--export=ALL,EXTRA=...`, because EXTRA now carries SPACES ("--overwrite
# --tail-temp 0.3 ...") and SLURM's --export parses its own comma/equals list.
# Keeping multi-word values out of that parser removes the whole question.
SUBMIT_ENV=()

submit() {   # submit <description> <sbatch args...>   -> job id on stdout
  local desc="$1"; shift
  echo "==> ${desc}" >&2
  { printf '   '; printf ' %q' "${SUBMIT_ENV[@]+"${SUBMIT_ENV[@]}"}" sbatch "$@"; printf '\n'; } >&2
  if [ "${DRY}" = "1" ]; then SUBMIT_ENV=(); echo "JOBID_DRY"; return 0; fi
  local out rc
  # Capture sbatch's status EXPLICITLY. Before 2026-09-08 this function ended in
  # `echo "$out" | awk ...`, so the FUNCTION's status was awk's -- which
  # succeeds on empty input. A rejected submission (QOSMaxSubmitJobPerUserLimit
  # is the one that bites here) therefore returned 0, `set -e` never fired, and
  # the script carried on building a dependency list from the jobs that HAD
  # landed. That is exactly how a scoring array got held on one of its two
  # training arrays and would have scored a fifth of a sweep without complaint.
  set +e
  out="$(env "${SUBMIT_ENV[@]+"${SUBMIT_ENV[@]}"}" sbatch "$@" 2>&1)"; rc=$?
  set -e
  SUBMIT_ENV=()
  echo "    ${out}" >&2
  if [ "${rc}" -ne 0 ]; then
    echo "FATAL: sbatch failed (exit ${rc}) for: ${desc}" >&2
    echo "       Nothing after this point was submitted. Anything already in the" >&2
    echo "       queue is unaffected and can be left running." >&2
    echo "       If this is QOSMaxSubmitJobPerUserLimit, the queue is full of" >&2
    echo "       PENDING array tasks (SLURM counts every one against the limit," >&2
    echo "       not just the running ones). Either wait for it to drain, or" >&2
    echo "       submit the large arrays in windows:" >&2
    echo "         THROTTLE=16 ./experiments/submit_chunked.sh experiments/gold.sbatch \\" >&2
    echo "             <n_tasks> 40 190 --export=ALL,CFGDIR=<dir>" >&2
    return "${rc}"
  fi
  local id; id="$(echo "${out}" | awk '/Submitted batch job/ {print $NF}')"
  if [ -z "${id}" ]; then
    echo "FATAL: sbatch reported success but printed no job id for: ${desc}" >&2
    return 1
  fi
  echo "${id}"
}

FILTER_ARG=""
[ -n "${TEMP_FILTER}" ] && FILTER_ARG=" --name-filter ${TEMP_FILTER}"

# ── A. rescore the existing sweep under the new metric set ───────────────────
if [ "${DO_RESCORE}" = "1" ]; then
  SUBMIT_ENV=(RUNS_ROOT=outputs/sec331 COHORTS=all NSHARD=8 EXTRA="--overwrite")
  submit "RESCORE outputs/sec331 at baseline (8 shards; metric set changed)" \
    --job-name=s331rescore \
    --array=0-7 \
    --output=sec331_rescore_%A_%a.log \
    experiments/evaluate_paper_metrics.sbatch >/dev/null
fi

# ── B. train the PLN re-sweep ────────────────────────────────────────────────
# Two INDEPENDENT sweeps, so two dependency chains: task 1 (the PLN re-sweep)
# scores outputs/sec331_pln, task 2 (root count) scores outputs/sec331_rootdepth.
# Chaining them together would hold each sweep's scoring on the other's training
# for no reason.
DEPS_PLN=""; DEPS_ROOT=""
if [ "${DO_TRAIN}" = "1" ]; then
  for spec in "pln:main:${MAIN_CMD}:cmd:03:00:00:${CONCURRENCY}" \
              "pln:main:${MAIN_HMC}:hmc:06:00:00:8" \
              "root:rootdepth:${ROOT_CMD}:cmd:03:00:00:${CONCURRENCY}" \
              "root:rootdepth:${ROOT_HMC}:hmc:06:00:00:8"; do
    IFS=: read -r sweep stage dir grp h m s conc <<<"${spec}"
    n=$(count_cfgs "${dir}")
    SUBMIT_ENV=(CFGDIR="${dir}")
    job=$(submit "TRAIN ${stage}/${grp} (${n} tasks, ${h}:${m}:${s})" \
      --job-name="s331${sweep}${grp}" \
      --time="${h}:${m}:${s}" \
      --array="0-$((n - 1))%${conc}" \
      --output="sec331_${stage}_${grp}_%A_%a.log" \
      experiments/gold.sbatch | tail -1)
    if [ "${sweep}" = "pln" ]; then DEPS_PLN="${DEPS_PLN:+${DEPS_PLN}:}${job}"
    else                           DEPS_ROOT="${DEPS_ROOT:+${DEPS_ROOT}:}${job}"; fi
  done
fi

# ── C. score the PLN re-sweep ────────────────────────────────────────────────
# afterany, not afterok: one failed training cell must not block scoring the
# rest. The scorer skips run dirs with no best_model.pt by itself.
DEP_PLN=(); DEP_ROOT=()
[ -n "${DEPS_PLN}" ]  && DEP_PLN=(--dependency="afterany:${DEPS_PLN}")
[ -n "${DEPS_ROOT}" ] && DEP_ROOT=(--dependency="afterany:${DEPS_ROOT}")
if [ "${DO_SCORE}" = "1" ]; then
  SUBMIT_ENV=(RUNS_ROOT=outputs/sec331_pln COHORTS=all NSHARD=8 EXTRA="--overwrite")
  submit "SCORE outputs/sec331_pln at baseline (8 shards${DEPS_PLN:+, held})" \
    --job-name=s331plnscore \
    "${DEP_PLN[@]+"${DEP_PLN[@]}"}" \
    --array=0-7 \
    --output=sec331_pln_score_%A_%a.log \
    experiments/evaluate_paper_metrics.sbatch >/dev/null
  SUBMIT_ENV=(RUNS_ROOT=outputs/sec331_rootdepth COHORTS=all NSHARD=8 EXTRA="--overwrite")
  submit "SCORE outputs/sec331_rootdepth at baseline (8 shards${DEPS_ROOT:+, held})" \
    --job-name=s331rootscore \
    "${DEP_ROOT[@]+"${DEP_ROOT[@]}"}" \
    --array=0-7 \
    --output=sec331_rootdepth_score_%A_%a.log \
    experiments/evaluate_paper_metrics.sbatch >/dev/null
fi

# ── D. temperature arms over both roots ──────────────────────────────────────
if [ "${DO_TEMP}" = "1" ]; then
  for T in ${TEMPS}; do
    for C in ${CUTOFFS}; do
      SUBMIT_ENV=(RUNS_ROOT=outputs/sec331 COHORTS=all NSHARD=8 \
                  EXTRA="--overwrite --tail-temp ${T} --tail-cutoff ${C}${FILTER_ARG}")
      submit "TEMP T=${T} c=${C} over outputs/sec331${FILTER_ARG}" \
        --job-name="s331T${T}" \
        --array=0-7 \
        --output="sec331_temp_${T}_${C}_%A_%a.log" \
        experiments/evaluate_paper_metrics.sbatch >/dev/null
      SUBMIT_ENV=(RUNS_ROOT=outputs/sec331_pln COHORTS=all NSHARD=8 \
                  EXTRA="--overwrite --tail-temp ${T} --tail-cutoff ${C}${FILTER_ARG}")
      submit "TEMP T=${T} c=${C} over outputs/sec331_pln${FILTER_ARG}${DEPS_PLN:+ (held)}" \
        --job-name="s331plnT${T}" \
        "${DEP_PLN[@]+"${DEP_PLN[@]}"}" \
        --array=0-7 \
        --output="sec331_pln_temp_${T}_${C}_%A_%a.log" \
        experiments/evaluate_paper_metrics.sbatch >/dev/null
      # The root-count sweep IS the mhattn/glasso1 pinned cell throughout, so
      # no name filter applies to it -- every cell is already the pinned one.
      SUBMIT_ENV=(RUNS_ROOT=outputs/sec331_rootdepth COHORTS=all NSHARD=8 \
                  EXTRA="--overwrite --tail-temp ${T} --tail-cutoff ${C}")
      submit "TEMP T=${T} c=${C} over outputs/sec331_rootdepth${DEPS_ROOT:+ (held)}" \
        --job-name="s331rootT${T}" \
        "${DEP_ROOT[@]+"${DEP_ROOT[@]}"}" \
        --array=0-7 \
        --output="sec331_rootdepth_temp_${T}_${C}_%A_%a.log" \
        experiments/evaluate_paper_metrics.sbatch >/dev/null
    done
  done
fi

echo
if [ "${DRY}" = "1" ]; then
  echo "(dry run — nothing submitted)"
else
  echo "submitted. watch with:  squeue -u \$USER"
  echo "if submission stopped with QOSMaxSubmitJobPerUserLimit, the tail did not"
  echo "land -- re-run the missing stage alone once the queue drains, e.g.:"
  echo "  ./experiments/sec331_pln_submit.sh --temp-only"
  echo "then:"
  echo "  ./sync_from_dsi.sh --root outputs/sec331           --slim"
  echo "  ./sync_from_dsi.sh --root outputs/sec331_pln       --slim"
  echo "  ./sync_from_dsi.sh --root outputs/sec331_rootdepth --slim"
  echo "  python experiments/sec331_scoreboard.py --promote"
fi

#!/usr/bin/env bash
#SBATCH --job-name=gold
# DSI cluster: partition=general (12h cap), single account association -> no
# --account needed. For RCC/Midway3 instead pass on the CLI:
#   sbatch --account=pi-marlee --partition=caslake experiments/gold.sbatch
#SBATCH --partition=general
# Measured from `scontrol show partition general` on DSI (2026-07):
#   MaxTime=12:00:00 (HARD cap - a longer --time is rejected)
#   DefMemPerCPU=7900, nodes carry ~515 GB, OverSubscribe=FORCE:4
# so --mem=64G is cheap here and 16G was actually BELOW the 4-cpu default.
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# --time: 2h, NOT the 12h partition maximum. Sized to the work, deliberately.
#
# Requesting the max is actively harmful near a maintenance reservation: SLURM
# refuses to start any job that cannot finish before the window opens, so a 12h
# request becomes unschedulable 12h ahead of it and every task pends with
# reason=PartitionTimeLimit while nodes sit idle. Observed 2026-08-17 against
# the hinds_power_2026 window (ALL_NODES): 10 tasks running, 22 pending, plenty
# of free slots, purely because the requested walltime did not fit.
#
# 2h is ~2.4x the longest VAE-family task ever recorded here (102.8 min over 480
# runs; 99th pct 50.7 min) and covers every cell in the gold/best/arch sets.
#SBATCH --time=02:00:00
#SBATCH --array=0-20%16
#SBATCH --output=gold_%A_%a.log
#
# THE GOLD MATRIX — one SLURM task per config under configs/treevae/gold/.
#
# Every model has exactly ONE modelled covariate, s_n = the study/sequencing
# batch, entering MrVI-style through a cross-attention u->z residual on a
# batch-corrected latent u (see src/treevae/model.py). Phenotype columns are
# carried as metadata for evaluation only.
#
#   cohorts   vatanen | hmp_ibdmdb | yachida | jiez   (single study -> unconditional)
#             combined4                               (those four pooled, 4 batches)
#             healthy_nonnewborn | disease_nonnewborn   (many batches)
#             hmc_denovo                              (HMC 16S, de-novo gg2 tree)
#   models    ltn (tree) | dtm (dm_tree) | ln (flat) | ltn_cov | ln_cov | mbgan
#   losses    elbo | elbo_mrvi        (VAE family on multi-batch cohorts)
#
# Validate the config catalog and check the count before submitting:
#   python experiments/gen_configs.py --validate
#   ls configs/treevae/gold/*.json | wc -l      # array may be wider than count
#
# Submit from the repo root:
#   python experiments/gen_configs.py --validate
#   ./sync_to_dsi.sh
#   ssh dpurizhansky@login.ds.uchicago.edu
#   cd ~/microbiome && sbatch experiments/gold.sbatch     # submit FROM the repo root
#
# Submitting from anywhere else needs the repo passed explicitly, because SLURM
# runs a spooled COPY of this script so $0 cannot locate it:
#   sbatch --export=ALL,REPO=$HOME/microbiome ~/microbiome/experiments/gold.sbatch
#
# Pull results back with ./sync_from_dsi.sh (outputs/ only; never touches src/).
set -euo pipefail

# ── locate the repo ─────────────────────────────────────────────────────────
# NOT via $0: sbatch COPIES the batch script into the node's spool directory and
# runs that copy, so $0 is /var/spool/slurmd/job.../slurm_script and
# `dirname $0`/.. lands on /var/spool. (Observed: every task failed with
# "cannot access '/var/spool/slurmd/configs/treevae/gold/*.json'".)
# SLURM_SUBMIT_DIR is the directory sbatch was invoked from, which per the header
# instructions is the repo root. REPO=... overrides; $0 is the last resort so the
# script still works when run directly outside SLURM.
for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/train_treevae.py" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root." >&2
  echo "       Tried REPO='${REPO:-}', SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-}'," >&2
  echo "       and \$0-relative '$(dirname "$0")/..'." >&2
  echo "       Submit from the repo root (cd ~/microbiome && sbatch experiments/gold.sbatch)" >&2
  echo "       or pass it explicitly: sbatch --export=ALL,REPO=\$HOME/microbiome ..." >&2
  exit 1
fi
cd "${ROOT}"
# IDX_OFFSET (default 0): SLURM rejects array indices >= MaxArraySize (1000 on
# DSI -- observed 2026-10-24 as "Invalid job array specification" for 1000-1049),
# so a config set larger than that is submitted as chunks --array=0-49 carrying
# IDX_OFFSET=1000, 1050, ... and this task runs config IDX_OFFSET + its index.
IDX=$(( ${IDX_OFFSET:-0} + ${SLURM_ARRAY_TASK_ID:-0} ))
# CFGDIR selects which config set this array runs (repo-relative or absolute).
# ALWAYS point a new sweep at its OWN directory: every task re-globs at start, so
# adding files to a directory with an array in flight reindexes the sort order and
# still-queued tasks would silently run the WRONG config.
CFGDIR="${CFGDIR:-configs/treevae/gold}"
case "${CFGDIR}" in /*) GOLD="${CFGDIR}" ;; *) GOLD="${ROOT}/${CFGDIR}" ;; esac

echo "=============================================================="
echo "gold task ${IDX}   host $(hostname)   $(date "+%Y-%m-%dT%H:%M:%S")"
echo "repo ${ROOT}   (submit dir '${SLURM_SUBMIT_DIR:-n/a}')"

# ── python: search $HOME first, because the NODE IMAGES DIFFER ───────────────
# Observed on DSI: `python3` has torch on q001 but NOT on g003 / i001-ds / m002,
# so half the array died instantly (ExitCode 1:0, 00:00:00 elapsed, ~17 MB RSS)
# on a probe that only tried python3/python. $HOME is shared across nodes, so a
# conda env under $HOME resolves identically everywhere — search those FIRST and
# treat the per-node system interpreters as the last resort.
CANDIDATES=()
[ -n "${PY:-}" ] && CANDIDATES+=("${PY}")
[ -n "${CONDA_PREFIX:-}" ] && CANDIDATES+=("${CONDA_PREFIX}/bin/python")
for env_glob in "${HOME}"/miniconda3/envs/*/bin/python \
                "${HOME}"/anaconda3/envs/*/bin/python \
                "${HOME}"/.conda/envs/*/bin/python \
                "${HOME}"/mambaforge/envs/*/bin/python \
                "${HOME}"/miniforge3/envs/*/bin/python; do
  [ -x "${env_glob}" ] && CANDIDATES+=("${env_glob}")
done
for base in "${HOME}"/miniconda3/bin/python "${HOME}"/anaconda3/bin/python; do
  [ -x "${base}" ] && CANDIDATES+=("${base}")
done
CANDIDATES+=(python3 python)

PY=""
echo "python search (node $(hostname)):"
for c in "${CANDIDATES[@]}"; do
  if ! command -v "$c" >/dev/null 2>&1; then
    echo "    -  ${c}: not found"; continue
  fi
  if "$c" -c 'import torch, pandas' >/dev/null 2>&1; then
    echo "    OK ${c}"; PY="$c"; break
  fi
  echo "    -  ${c}: present but no torch/pandas"
done
if [ -z "${PY}" ]; then
  echo "FATAL: no python with torch+pandas on node $(hostname)." >&2
  echo "       Tried: ${CANDIDATES[*]}" >&2
  echo "       The DSI node images differ — a \$HOME conda env is the portable fix:" >&2
  echo "         conda create -n genai python=3.10 && conda activate genai && pip install -r requirements.txt" >&2
  echo "       then resubmit with:  sbatch --export=ALL,PY=\$HOME/miniconda3/envs/genai/bin/python ..." >&2
  exit 1
fi
echo "python ${PY}  ($("${PY}" --version 2>&1))"

# ── configs: an EMPTY match must be a hard error, not a silent success ───────
# This is the failure that bit us: if the repo was submitted before
# configs had been synced, the glob matched nothing, every array task took the
# "nothing to do" branch and exited 0. All 72 tasks reported COMPLETED in
# seconds with no error anywhere. Never again: no configs == exit 1.
# CFGLIST (optional): a FILE of config paths, one per line, used instead of
# globbing CFGDIR -- how a resubmission runs only the cells still missing. The
# file is written once per submission and never edited, so indices are stable.
CONFIGS=()
if [ -n "${CFGLIST:-}" ]; then
  case "${CFGLIST}" in /*) LIST="${CFGLIST}" ;; *) LIST="${ROOT}/${CFGLIST}" ;; esac
  if [ ! -f "${LIST}" ]; then
    echo "FATAL: CFGLIST ${LIST} does not exist." >&2
    exit 1
  fi
  while IFS= read -r line; do
    case "${line}" in "") ;; /*) CONFIGS+=("${line}") ;; *) CONFIGS+=("${ROOT}/${line}") ;; esac
  done < "${LIST}"
  SRC_DESC="list ${CFGLIST}"
else
  if [ ! -d "${GOLD}" ]; then
    echo "FATAL: ${GOLD} does not exist." >&2
    echo "       Restore the active configs and re-sync." >&2
    exit 1
  fi
  while IFS= read -r line; do CONFIGS+=("$line"); done < <(find "${GOLD}" -maxdepth 1 -name '*.json' | sort)
  SRC_DESC="${GOLD}"
fi
N=${#CONFIGS[@]}
if (( N == 0 )); then
  echo "FATAL: no configs in ${SRC_DESC}." >&2
  echo "       Restore the active configs and re-sync." >&2
  exit 1
fi
echo "configs ${N} found in ${SRC_DESC}"

# Only NOW is an out-of-range index benign — it means --array is wider than the
# config set, which is a submission choice, not a broken deployment.
if (( IDX >= N )); then
  echo "task ${IDX} is beyond the ${N} configs — nothing to do (narrow --array to 0-$((N-1)))"
  exit 0
fi

CFG="${CONFIGS[$IDX]}"
NAME="$(basename "${CFG}" .json)"

# ── SKIP AN ALREADY-TRAINED CELL (added 2026-09-13) ──────────────────────────
# train_treevae.py overwrites best_model.pt unconditionally, and this script
# used to invoke it unconditionally, so resubmitting an array to pick up a
# handful of MISSING cells retrained every cell in the config directory. Two
# ways that bites: it races any scoring job reading those checkpoints, and --
# because the source moves between sweeps -- a retrained cell is not
# necessarily the model that produced the metrics sitting next to it.
#
# Default is now SKIP. Set FORCE_RETRAIN=1 to retrain regardless, which is the
# right flag when the model code genuinely changed and you mean to redo a cell.
OUT_DIR="$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1]))['out_dir'])" "${CFG}")"
if [ -z "${FORCE_RETRAIN:-}" ] && [ -f "${ROOT}/${OUT_DIR}/best_model.pt" ]; then
  echo "task ${IDX}/${N}   config ${NAME}   ALREADY TRAINED -> skipping"
  echo "  ${OUT_DIR}/best_model.pt exists. Set FORCE_RETRAIN=1 to retrain."
  exit 0
fi

# Optional runtime cohort lock.  The dedicated HMC-QC zoo wrapper sets this so
# even a stale/mis-synced catalog fails before training rather than launching a
# historical raw hmc_denovo cohort by mistake.  The validator deliberately
# allows tree_path=assets/hmc_denovo_tree.nwk: that is the correct broad gg2 tree
# asset, pruned at load time to the exact HMC-QC taxon set.
if [ -n "${REQUIRE_COHORT:-}" ]; then
  case "${REQUIRE_COHORT}" in
    hmc_qc)
      "${PY}" experiments/build_hmc_qc_zoo.py --validate-one "${CFG}"
      ;;
    *)
      echo "FATAL: unsupported REQUIRE_COHORT='${REQUIRE_COHORT}'." >&2
      exit 1
      ;;
  esac
fi

# route each model type to its own training entrypoint
MODEL="$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1])).get('model','tree'))" "${CFG}")"
case "${MODEL}" in
  mbgan)  SCRIPT=experiments/train_mbgan.py ;;
  tree|flat|dm_tree|dm_flat|ltn_cov|ln_cov|pln|pln_tree) SCRIPT=experiments/train_treevae.py ;;
  *) echo "FATAL: inactive model '${MODEL}' in ${CFG}." >&2; exit 1 ;;
esac
if [ ! -f "${ROOT}/${SCRIPT}" ]; then
  echo "FATAL: ${ROOT}/${SCRIPT} missing — the repo did not sync completely." >&2
  exit 1
fi

echo "task ${IDX}/${N}   config ${NAME}   model ${MODEL}   -> ${SCRIPT}"
echo "=============================================================="

"${PY}" "${ROOT}/${SCRIPT}" --config "${CFG}"

echo "task ${IDX} (${NAME}) finished $(date "+%Y-%m-%dT%H:%M:%S")"

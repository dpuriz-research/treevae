#!/usr/bin/env bash
#SBATCH --job-name=sigz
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
#SBATCH --time=04:00:00
#SBATCH --array=0-391%24
#SBATCH --output=sigz_%A_%a.log
#
# THE Sigma(z) SWEEP -- 392 cells, one SLURM task each.
#
# Does amortizing the psi covariance close the LTN/DM gap? DM/DTM have always
# decoded BOTH Dirichlet/Beta parameters from z, while every LTN-family model
# decoded only the MEAN and kept Sigma as a global nn.Parameter. So every
# previous LTN-vs-DM comparison here was homoscedastic-vs-heteroscedastic. This
# sweep runs psi_hetero (Sigma decoded per sample) against a MATCHED global-Sigma
# twin on every cell, so the difference is attributable to that one change.
#
#   cohorts   all 12 (ALL_COHORTS)
#   psi_cov   diag | lowrank | full   x {global, Sigma(z)}   + glasso (global only)
#   uz_type   mhattn | film | linear  (ONE level on the 4 single-study cohorts:
#             they have one batch, so self.uz is None and the three build a
#             byte-identical model -- verified same params, same loss to 6 dp)
#   gate      none | "gate" (learned per-sample Bernoulli AND batch-wide mask)
#   loss      elbo throughout
#
# --time=04:00:00, not gold.sbatch's 2h: the `full`+hetero cells carry a
# full-rank per-sample covariance head (2.3M params on combined4) and are the
# slowest in the set. The two HMC cohorts are capped at subsample=20000 in the
# config -- uncapped they run ~150 epochs on ~102k samples and would hit the
# wall. Both arms of every HMC cell share the cap, so the contrast stays matched.
#
# Regenerate and check the count BEFORE submitting:
#   python experiments/gen_configs.py --set sigz
#   ls configs/treevae/sweep_sigz/*.json | wc -l      # must equal the --array size
#
# Submit from the repo root, after ./sync_to_dsi.sh:
#   cd ~/microbiome && sbatch experiments/sigz.sbatch
# Then score:
#   python experiments/score_zoo.py --cohorts <cohort> --gen-mode prior
#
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
IDX=${SLURM_ARRAY_TASK_ID:-0}
# CFGDIR selects which config set this array runs (repo-relative or absolute).
# ALWAYS point a new sweep at its OWN directory: every task re-globs at start, so
# adding files to a directory with an array in flight reindexes the sort order and
# still-queued tasks would silently run the WRONG config.
CFGDIR="${CFGDIR:-configs/treevae/sweep_sigz}"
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
if [ ! -d "${GOLD}" ]; then
  echo "FATAL: ${GOLD} does not exist." >&2
  echo "       Restore the active configs and re-sync." >&2
  exit 1
fi
CONFIGS=()
while IFS= read -r line; do CONFIGS+=("$line"); done < <(find "${GOLD}" -maxdepth 1 -name '*.json' | sort)
N=${#CONFIGS[@]}
if (( N == 0 )); then
  echo "FATAL: no *.json in ${GOLD}." >&2
  echo "       Restore the active configs and re-sync." >&2
  exit 1
fi
echo "configs ${N} found in ${GOLD}"

# Only NOW is an out-of-range index benign — it means --array is wider than the
# config set, which is a submission choice, not a broken deployment.
if (( IDX >= N )); then
  echo "task ${IDX} is beyond the ${N} configs — nothing to do (narrow --array to 0-$((N-1)))"
  exit 0
fi

CFG="${CONFIGS[$IDX]}"
NAME="$(basename "${CFG}" .json)"

# route each model type to its own training entrypoint
MODEL="$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1])).get('model','tree'))" "${CFG}")"
case "${MODEL}" in
  mbgan)  SCRIPT=experiments/train_mbgan.py ;;
  tree|flat|dm_tree|dm_flat|ltn_cov|ln_cov) SCRIPT=experiments/train_treevae.py ;;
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

#!/usr/bin/env bash
#SBATCH --job-name=sec331_bioval
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-1%2
#SBATCH --output=sec331_bioval_%A_%a.log
#
# Submit from the DSI repo root after syncing source code:
#   cd ~/microbiome && sbatch experiments/biological_validation.sbatch
# Task 0: leave-one-study-out disease prediction. Task 1: literature taxa.
# Results go inside the selected run and can be pulled with:
#   ./sync_from_dsi.sh --root outputs/sec331_100k --cohort disease_nonnewborn \
#     --only 'disease_nonnewborn_dtm_uzmhattn' --slim
# The remote outputs/sec331_100k checkpoint must already exist: sync_to_dsi.sh
# intentionally excludes model outputs. A local --slim pull omits the checkpoint.
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "$cand" ] && [ -f "$cand/experiments/py.sh" ]; then
    ROOT="$cand"
    break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo 'FATAL: submit from the repo root or set REPO to its absolute path.' >&2
  exit 1
fi
cd "$ROOT"

RUN_DIR="${RUN_DIR:-outputs/sec331_100k/disease_nonnewborn/disease_nonnewborn_dtm_uzmhattn}"
OUT_ROOT="${OUT_ROOT:-$RUN_DIR}"
TASK="${SLURM_ARRAY_TASK_ID:-${BIO_TASK:-0}}"
DEVICE="${DEVICE:-cpu}"

if [ ! -f "$RUN_DIR/best_model.pt" ]; then
  echo "FATAL: missing checkpoint $RUN_DIR/best_model.pt" >&2
  exit 1
fi
for input in curatedMetagenomicData_output/relative_abundance.parquet \
             curatedMetagenomicData_output/sample_metadata.parquet \
             assets/metaphlan3_tree.nwk; do
  if [ ! -f "$input" ]; then
    echo "FATAL: missing model input $input on DSI." >&2
    echo 'The cohort loader needs the real data files; an .icloud placeholder is insufficient.' >&2
    exit 1
  fi
done

echo "biological validation task $TASK on $(hostname) at $(date '+%Y-%m-%dT%H:%M:%S')"
echo "repo $ROOT; run $RUN_DIR; outputs $OUT_ROOT; device $DEVICE"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export REQUIRE='torch, pandas, sklearn, scipy, matplotlib'

case "$TASK" in
  0)
    ./experiments/py.sh experiments/evaluate_disease_loso.py \
      --run "$RUN_DIR" \
      --out-dir "$OUT_ROOT/disease_loso" \
      --device "$DEVICE"
    ;;
  1)
    ./experiments/py.sh experiments/evaluate_literature_taxa.py \
      --run-dir "$RUN_DIR" \
      --root "$ROOT" \
      --out-dir "$OUT_ROOT/literature_taxa" \
      --disease both \
      --min-per-arm 10 \
      --draws 32 \
      --seed 42 \
      --device "$DEVICE"
    ;;
  *)
    echo "FATAL: task $TASK is outside the 0-1 array." >&2
    exit 2
    ;;
esac

echo "finished task $TASK at $(date '+%Y-%m-%dT%H:%M:%S')"

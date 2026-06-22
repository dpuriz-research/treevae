#!/usr/bin/env bash
# run_training.sh — Train all TreeRatioVAE configs, tee each run's output to logs/
#
# Usage:
#   bash run_training.sh                    # all configs
#   bash run_training.sh default taxapln   # specific configs by name

set -euo pipefail

PY=/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python
ROOT="$(cd "$(dirname "$0")" && pwd)"
TRAIN="$ROOT/experiments/train_treevae.py"
LOGS="$ROOT/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGS"

# All available configs (in run order — cheaper/faster first)
declare -A CONFIGS=(
  [default]="configs/treevae/default.json"
  [taxapln]="configs/treevae/taxapln.json"
  [cmd_cond_disease]="configs/treevae/cmd_cond_disease.json"
  [cmd_cond_combo]="configs/treevae/cmd_cond_combo.json"
  [hmc]="configs/treevae/hmc.json"
  [hmc_taxonomy]="configs/treevae/hmc_taxonomy.json"
)

# If names passed as args, run only those; otherwise run all
if [ $# -gt 0 ]; then
  NAMES=("$@")
else
  NAMES=(default taxapln cmd_cond_disease cmd_cond_combo hmc hmc_taxonomy)
fi

echo "Logs → $LOGS"
echo "Runs : ${NAMES[*]}"
echo "========================================"

FAILED=()
for NAME in "${NAMES[@]}"; do
  CFG="${CONFIGS[$NAME]:-}"
  if [ -z "$CFG" ]; then
    echo "[SKIP] unknown config '$NAME'"
    continue
  fi
  LOG="$LOGS/${NAME}.log"
  echo ""
  echo "▶ $NAME  ($CFG)"
  echo "  log: $LOG"
  START=$(date +%s)
  if $PY "$TRAIN" --config "$ROOT/$CFG" 2>&1 | tee "$LOG"; then
    END=$(date +%s)
    echo "✓ $NAME done in $(( END - START ))s"
  else
    END=$(date +%s)
    echo "✗ $NAME FAILED after $(( END - START ))s — see $LOG"
    FAILED+=("$NAME")
  fi
done

echo ""
echo "========================================"
echo "Logs saved to $LOGS/"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"
  exit 1
else
  echo "All runs completed."
fi

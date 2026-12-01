#!/usr/bin/env bash
# run_training.sh — run the GOLD config matrix LOCALLY, one config at a time.
#
# The matrix lives in configs/treevae/gold/. For the cluster use
# experiments/gold.sbatch instead
# (one SLURM array task per config) — see CLAUDE.md.
#
# Usage:
#   bash run_training.sh                       # every config, in order
#   bash run_training.sh combined4             # every config whose name matches
#   bash run_training.sh combined4_ltn_elbo    # one exact config
#   EPOCHS=5 bash run_training.sh combined4    # smoke run (override epochs)
#
# Each run tees to logs/<timestamp>/<name>.log; failures are collected and
# reported at the end rather than aborting the sweep.

set -uo pipefail

PY="${PY:-/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
GOLD="$ROOT/configs/treevae/gold"
LOGS="$ROOT/logs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGS"

if [ ! -d "$GOLD" ]; then
  echo "No $GOLD — restore or provide the active config catalog first."
  exit 1
fi

# select configs: all, or those matching any argument as a substring
CONFIGS=()
if [ $# -gt 0 ]; then
  for f in "$GOLD"/*.json; do
    name="$(basename "$f" .json)"
    for pat in "$@"; do
      case "$name" in *"$pat"*) CONFIGS+=("$f"); break ;; esac
    done
  done
else
  for f in "$GOLD"/*.json; do CONFIGS+=("$f"); done
fi

if [ ${#CONFIGS[@]} -eq 0 ]; then
  echo "No configs matched: $*"; exit 1
fi

echo "Logs → $LOGS"
echo "Runs : ${#CONFIGS[@]} config(s)"
echo "========================================"

FAILED=()
for CFG in "${CONFIGS[@]}"; do
  NAME="$(basename "$CFG" .json)"
  MODEL="$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1])).get('model','tree'))" "$CFG")"
  case "$MODEL" in
    mbgan)  SCRIPT=experiments/train_mbgan.py ;;
    tree|flat|dm_tree|dm_flat|ltn_cov|ln_cov) SCRIPT=experiments/train_treevae.py ;;
    *) echo "Inactive model '$MODEL' in $CFG"; FAILED+=("$NAME"); continue ;;
  esac

  EXTRA=()
  [ -n "${EPOCHS:-}" ] && EXTRA+=(--epochs "$EPOCHS")
  [ -n "${SUBSAMPLE:-}" ] && EXTRA+=(--subsample "$SUBSAMPLE")

  echo ""
  echo "▶ $NAME  [$MODEL]  ($SCRIPT)"
  START=$(date +%s)
  if "$PY" "$ROOT/$SCRIPT" --config "$CFG" ${EXTRA[@]+"${EXTRA[@]}"} \
       2>&1 | tee "$LOGS/$NAME.log" | tail -3; then
    echo "✓ $NAME done in $(( $(date +%s) - START ))s"
  else
    echo "✗ $NAME FAILED after $(( $(date +%s) - START ))s — see $LOGS/$NAME.log"
    FAILED+=("$NAME")
  fi
done

echo ""
echo "========================================"
echo "Logs saved to $LOGS/"
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "All ${#CONFIGS[@]} run(s) succeeded."
else
  echo "${#FAILED[@]} of ${#CONFIGS[@]} run(s) FAILED:"
  printf '  %s\n' "${FAILED[@]}"
  exit 1
fi

#!/usr/bin/env bash
# Resumable two-worker local runner for the matched 48-cell cMD batch-RE grid.
# Two workers with two BLAS threads each fit the host's 8 cores / 8 GiB without
# the severe oversubscription caused by each PyTorch process taking every core.

set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python}"
CFGDIR="$ROOT/configs/treevae/cmd_age12plus_batchre_local_20260824"
LOGDIR="$ROOT/logs/cmd_age12plus_batchre_local_20260824"
mkdir -p "$LOGDIR"

if [ ! -x "$PY" ]; then
  echo "Python is not executable: $PY" >&2
  exit 1
fi

"$PY" "$ROOT/experiments/build_cmd_age12plus_batchre_local.py" --validate || exit 1

CONFIGS=()
while IFS= read -r line; do CONFIGS+=("$line"); done \
  < <(find "$CFGDIR" -maxdepth 1 -name '*.json' -print | sort)

if [ ${#CONFIGS[@]} -ne 48 ]; then
  echo "Expected 48 configs; found ${#CONFIGS[@]}" >&2
  exit 1
fi

echo "[$(date '+%F %T')] starting/resuming ${#CONFIGS[@]} cMD batch-RE runs"
echo "Python: $PY"
echo "Logs: $LOGDIR"

run_one() {
  cfg="$1"
  name="$(basename "$cfg" .json)"
  out_dir="$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["out_dir"])' "$cfg")"
  case "$out_dir" in
    /*) out_abs="$out_dir" ;;
    *) out_abs="$ROOT/$out_dir" ;;
  esac
  if [ -s "$out_abs/best_model.pt" ]; then
    echo "[$(date '+%F %T')] SKIP $name (checkpoint exists)"
    return 0
  fi

  echo "[$(date '+%F %T')] START $name"
  start=$(date +%s)
  if OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
     MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" \
     VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-2}" \
     PYTHONUNBUFFERED=1 \
     "$PY" "$ROOT/experiments/train_treevae.py" --config "$cfg" \
       >"$LOGDIR/$name.log" 2>&1; then
    elapsed=$(( $(date +%s) - start ))
    echo "[$(date '+%F %T')] DONE $name (${elapsed}s)"
    return 0
  else
    elapsed=$(( $(date +%s) - start ))
    echo "[$(date '+%F %T')] FAIL $name (${elapsed}s; see $LOGDIR/$name.log)"
    return 1
  fi
}

failed=0
i=0
while [ $i -lt ${#CONFIGS[@]} ]; do
  pids=()
  names=()
  slot=0
  while [ $slot -lt 2 ] && [ $i -lt ${#CONFIGS[@]} ]; do
    cfg="${CONFIGS[$i]}"
    run_one "$cfg" &
    pids+=("$!")
    names+=("$(basename "$cfg" .json)")
    i=$((i + 1))
    slot=$((slot + 1))
  done
  j=0
  while [ $j -lt ${#pids[@]} ]; do
    if ! wait "${pids[$j]}"; then
      echo "FAILED ${names[$j]}"
      failed=$((failed + 1))
    fi
    j=$((j + 1))
  done
done

echo "[$(date '+%F %T')] finished: failed=$failed"
if [ $failed -gt 0 ]; then
  exit 1
fi

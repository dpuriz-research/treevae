#!/usr/bin/env bash
# score_all.sh — run experiments/score_one.py over every run under outputs/gold/,
# writing metrics.json + metrics_per_batch.csv into each run dir.
#
# score_one.py computes, per run:
#   mmd2_equal_batch / mmd2_pooled          RBF-kernel MMD^2 on CLR coordinates
#   rdr_hellinger2_* (h^2)                  squared Hellinger between real p and
#                                           the 50/50 real/generated mixture m
#                                           (Xu, Wei & Ma, arXiv 2510.25507).
#                                           Bounded [0, 0.293]; LOWER is better.
#
# Each invocation is a separate process that rebuilds the data bundle (~30 s of
# tree pruning), which dominates runtime — hence the parallel fan-out.
#
# Usage:
#   bash experiments/score_all.sh                  # all runs, 4-way parallel
#   bash experiments/score_all.sh 8                # 8-way parallel
#   bash experiments/score_all.sh 4 combined4      # only runs matching a pattern
#
# Idempotent: a run that already has metrics.json is skipped, so it is safe to
# re-run after syncing more results down.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python}"
JOBS="${1:-4}"
PATTERN="${2:-}"

cd "$ROOT"
mapfile_compat() { while IFS= read -r l; do echo "$l"; done; }

TODO=()
while IFS= read -r ck; do
  d="$(dirname "$ck")"
  [ -n "$PATTERN" ] && case "$d" in *"$PATTERN"*) ;; *) continue ;; esac
  [ -f "$d/metrics.json" ] && continue          # already scored
  model="$($PY -c 'import sys,torch; print(torch.load(sys.argv[1],map_location="cpu",weights_only=False).get("model_type","tree"))' "$ck")"
  case "$model" in
    tree|flat|dm_tree|dm_flat|ltn_cov|ln_cov|mbgan) ;;
    *) continue ;;
  esac
  TODO+=("$d")
done < <(find outputs/gold -name best_model.pt | sort)

echo "runs to score: ${#TODO[@]}  (parallel: $JOBS)"
[ ${#TODO[@]} -eq 0 ] && { echo "nothing to do"; exit 0; }

printf '%s\n' "${TODO[@]}" | xargs -P "$JOBS" -I{} sh -c \
  '"$0" experiments/score_one.py --run "$1" >/dev/null 2>&1 && echo "  ok   $1" || echo "  FAIL $1"' \
  "$PY" {}

echo
echo "scored: $(find outputs/gold -name metrics.json | wc -l | tr -d " ") runs have metrics.json"

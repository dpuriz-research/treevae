#!/usr/bin/env bash
# Submit Gaussian-kernel MMD^2 scoring (experiments/evaluate_mmd.py) for every
# run the thesis presents -- the same five arrays as the covariance scorer
# (baseline 1,441 runs in 32 shards, four tail-temperature arms of 115 in 8),
# each with an afterany collect job writing outputs/_mmd/metrics_mmd_all*.csv.
# Runs already scored under the current measure are reused, not recomputed.
# Run on the DSI login node from the repo root, after ./sync_to_dsi.sh:
#   cd ~/microbiome
#   ./experiments/mmd_submit.sh --dry-run
#   ./experiments/mmd_submit.sh
# Pull back with: ./sync_from_dsi.sh --root outputs/_mmd --scores-only
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
PREFIX=mmd SCRIPT=experiments/evaluate_mmd.py \
  exec bash experiments/cov_frobenius_submit.sh "$@"

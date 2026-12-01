#!/usr/bin/env bash
#SBATCH --job-name=k_heterosc
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 5h: inference only, no training. Per-run cost is dominated by measure 3's
# cross-validated classifier, which scales with the number of batches (hmc_qc
# has 322). Bundles are cached per COHORT now (treevae.bundle_signature), so
# each shard pays HMC's two-pass load once rather than once per run.
#SBATCH --time=05:00:00
#SBATCH --array=0-7
#SBATCH --output=sec331_100k_hetero_score_%A_%a.log
#
# Section 3.3.1 scoring: Ground Truth Evaluation / Generative Fidelity / Batch
# Predictability (experiments/evaluate_paper_metrics.py) over every trained run
# under outputs/sec331, in 8 contiguous shards so each shard covers whole
# cohorts and shares their bundles.
#
# Submit AFTER the two training arrays, from the repo root:
#   cd ~/microbiome && sbatch experiments/sec331_score.sbatch
#
# Or chain it so it starts on its own (afterany, not afterok: one failed
# training cell must not block scoring the rest):
#   CMD=$(sbatch --parsable experiments/sec331_cmd.sbatch)
#   HMC=$(sbatch --parsable experiments/sec331_hmc.sbatch)
#   sbatch --dependency=afterany:$CMD:$HMC experiments/sec331_score.sbatch
#
# Writes <run>/metrics_paper.json per run plus one
# outputs/sec331/_paper_metrics_scoreboard_shard<i>of8.csv per shard.
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/evaluate_paper_metrics.sbatch" ]; then
    ROOT="${cand}"; break
  fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root. Submit from it:" >&2
  echo "  cd ~/microbiome && sbatch experiments/sec331_score.sbatch" >&2
  exit 1
fi

# SLURM redirects stdout to a FILE, so Python block-buffers it (~8 KB) and a
# job that is working normally can show an almost-empty log for minutes. That
# is indistinguishable from a hang while you are watching it. Unbuffer.
export PYTHONUNBUFFERED=1

# RUNS_ROOT is the load-bearing one: evaluate_paper_metrics.py defaults to
# outputs/gold, and this sweep writes outputs/sec331.
export RUNS_ROOT="${RUNS_ROOT:-outputs/sec331_100k_hetero}"
export COHORTS="${COHORTS:-all}"
export EXTRA="${EXTRA:---overwrite}"
# NSHARD is left unset on purpose: the shared script falls back to
# SLURM_ARRAY_TASK_COUNT, so the shard count always matches the --array above.

exec bash "${ROOT}/experiments/evaluate_paper_metrics.sbatch"

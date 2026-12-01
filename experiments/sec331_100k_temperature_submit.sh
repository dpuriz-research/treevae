#!/usr/bin/env bash
# Submit the established tail-temperature grid against sec331_100k.
# Run on DSI after ./sync_to_dsi.sh:
#   cd ~/microbiome
#   ./experiments/sec331_100k_temperature_submit.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${REPO_ROOT}"

DRY=0
if [ "${1:-}" = "--dry-run" ] || [ "${1:-}" = "-n" ]; then
  DRY=1
elif [ "$#" -gt 0 ]; then
  echo "usage: $0 [--dry-run]" >&2
  exit 2
fi

# Main matrix only: use the same name rule as the scoring wrapper.  This excludes
# free-bits runs and the two HMC Poisson-start ablations even though the latter
# also end in `_uzmhattn`. 23 reference cells/cohort x 5 cohorts = 115.
if [ "${DRY}" = 0 ]; then
  NAME_RE='^.+_(plntree|pln|ltn|ln|dtm|dm)(_(diag|lowrank|full|glasso1|glasso10|glasso100))?_uzmhattn$'
  got=0
  while IFS= read -r -d '' ckpt; do
    run_dir="${ckpt%/best_model.pt}"
    run_name="${run_dir##*/}"
    if [[ "${run_name}" =~ ${NAME_RE} ]]; then
      got=$((got + 1))
    fi
  done < <(find outputs/sec331_100k -name best_model.pt -print0)
  if [ "${got}" != 115 ]; then
    echo "FATAL: found ${got}/115 sec331_100k mhattn checkpoints on DSI." >&2
    echo "Finish or restore the main-matrix checkpoints before temperature scoring." >&2
    exit 1
  fi
fi

submit_one() {
  local temp="$1" cutoff="$2" tag="$3"
  if [ "${DRY}" = 1 ]; then
    echo "sbatch --job-name=s331temp${tag} --export=ALL,TAIL_TEMP=${temp},TAIL_CUTOFF=${cutoff},NSHARD=8 experiments/sec331_100k_temperature_score.sbatch"
    return
  fi
  sbatch \
    --job-name="s331temp${tag}" \
    --output="sec331_100k_temperature_${tag}_%A_%a.log" \
    --export=ALL,TAIL_TEMP="${temp}",TAIL_CUTOFF="${cutoff}",NSHARD=8 \
    experiments/sec331_100k_temperature_score.sbatch
}

# T=1 is already metrics_paper.json. These four settings reproduce the
# established Chapter 3 grid on the corrected sec331_100k checkpoints.
submit_one 0.5 0.001 05c001
submit_one 0.3 0.001 03c001
submit_one 0.5 0.01 05c01
submit_one 0.3 0.01 03c01

if [ "${DRY}" = 1 ]; then
  echo "dry run complete; nothing submitted"
else
  echo "submitted four 8-shard arrays (32 scoring tasks total)"
fi

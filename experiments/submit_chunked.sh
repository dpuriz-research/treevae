#!/usr/bin/env bash
# Submit a large job array in CHUNKS that fit the QOS submit limit.
#
# WHY: `--array=0-391%24` throttles how many tasks RUN at once, but SLURM counts
# every PENDING array task against MaxSubmitJobPerUser. A 392-task array is 392
# submitted jobs the instant it lands, so a limit of e.g. 200 rejects the whole
# thing with QOSMaxSubmitJobPerUserLimit even though only 24 would ever run.
# This submits a window at a time and waits for the queue to drain below the
# limit before sending the next one.
#
#   ./experiments/submit_chunked.sh experiments/sigz.sbatch 392 [CHUNK] [LIMIT] [sbatch args...]
#
# CHUNK defaults to 100, LIMIT to 190 (leave headroom for other jobs). Find your
# real ceiling with:
#   sacctmgr -n show qos format=name,maxsubmitjobsperuser,maxjobsperuser
#   sacctmgr -n show assoc user=$USER format=account,qos,maxsubmit,maxjobs
#
# Anything after LIMIT is passed straight to sbatch, which is how a non-default
# config set is selected -- gold.sbatch reads CFGDIR from the environment:
#   ./experiments/submit_chunked.sh experiments/gold.sbatch 405 100 190 \
#       --export=ALL,CFGDIR=configs/treevae/recut_20260904
#
# THROTTLE (env, default 16) is the %N concurrency cap appended to each chunk's
# --array. It MUST be set here: a CLI --array replaces the sbatch header's
# spec wholesale, including its own %N, so without this a 100-task chunk would
# run 100-wide instead of the header's intended 16.
set -euo pipefail
SB="${1:?usage: submit_chunked.sh <sbatch file> <n_tasks> [chunk] [limit] [sbatch args...]}"
N="${2:?need the total task count}"
CHUNK="${3:-100}"
LIMIT="${4:-190}"
shift $(( $# < 4 ? $# : 4 ))
EXTRA=("$@")
THROTTLE="${THROTTLE:-16}"
[ -f "$SB" ] || { echo "FATAL: no such sbatch file: $SB" >&2; exit 1; }

queued() { squeue -h -u "$USER" -t pending,running -r 2>/dev/null | wc -l | tr -d ' '; }

start=0
while [ "$start" -lt "$N" ]; do
  end=$(( start + CHUNK - 1 )); [ "$end" -ge "$N" ] && end=$(( N - 1 ))
  want=$(( end - start + 1 ))
  # wait until this chunk fits under the ceiling
  while [ "$(( $(queued) + want ))" -gt "$LIMIT" ]; do
    echo "  $(date +%H:%M:%S)  queue=$(queued), need $want, limit $LIMIT -- waiting 120s"
    sleep 120
  done
  echo "submitting tasks ${start}-${end}  (queue currently $(queued))"
  sbatch --array="${start}-${end}%${THROTTLE}" ${EXTRA[@]+"${EXTRA[@]}"} "$SB"
  start=$(( end + 1 ))
  sleep 5
done
echo "all ${N} tasks submitted"

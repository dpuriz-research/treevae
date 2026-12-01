#!/usr/bin/env bash
# Run one sweep end to end, unattended, on the login node:
#   [wait for the given preflight jobs; every <SWEEP>_preflight_<id>.log must
#    end PREFLIGHT OK] -> train -> wait for its queue to empty -> score.
# Start it detached so it survives the editor/SSH session:
#   SWEEP=uncond setsid nohup ./experiments/sweep_chain.sh [preflight_jobid ...] \
#       > uncond_chain.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
: "${SWEEP:?set SWEEP}"
P="${SWEEP:0:6}"
say() { echo "$(date "+%F %T")  $*"; }
gone() { local out; out=$(squeue -h -u "$USER" -j "$1" 2>/dev/null) || return 1; [ -z "$out" ]; }
empty_twice() {   # wait until no job named $1 is queued, seen empty twice in a row
  local empty=0 out
  while [ "$empty" -lt 2 ]; do
    if out=$(squeue -h -u "$USER" -r -n "$1" 2>/dev/null); then
      if [ -z "$out" ]; then empty=$((empty + 1)); else empty=0; fi
    fi
    [ "$empty" -lt 2 ] && sleep 300
  done
}
if [ "$#" -gt 0 ]; then
  ids=$(IFS=,; echo "$*")
  say "waiting for preflight jobs ${ids}"
  until gone "${ids}"; do sleep 60; done
  for id in "$@"; do
    if ! grep -q "^PREFLIGHT OK" "${SWEEP}_preflight_${id}.log" 2>/dev/null; then
      say "preflight ${id} did not end PREFLIGHT OK -- NOT training"; exit 1
    fi
  done
  say "preflight OK"
fi
say "submitting training"
SWEEP="${SWEEP}" ./experiments/sweep_submit.sh train || { say "train submission failed"; exit 1; }
sleep 60
empty_twice "${P}tr"
say "training queue empty"
SWEEP="${SWEEP}" ./experiments/sweep_submit.sh status
say "submitting scoring"
SWEEP="${SWEEP}" ./experiments/sweep_submit.sh score
say "scoring submitted"

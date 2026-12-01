#!/usr/bin/env bash
# Push the repo to RCC Midway3 scratch, surviving a flaky link.
#
#   ./sync_to_rcc.sh jobs    # what the cluster jobs need: code, configs, the two trees, cMD data
#   ./sync_to_rcc.sh rest    # outputs/, HMC tables, thesis files
#   ./sync_to_rcc.sh all     # both
#
# Run it in the FOREGROUND and approve Duo once. Do not append `&` and do not
# press Ctrl-Z: a backgrounded or suspended ssh waiting on the password prompt
# stops (state T) and every later transfer queues behind it. Ctrl-C to stop.
#
# Why it looks like this (measured 2026-11-05/06): transfers to midway3 stalled
# mid-file with no error, and macOS rsync 2.6.9 has no default timeout, so a
# stall hung forever. Here:
#   * ONE ssh master connection is opened up front (the only password + Duo),
#     and every rsync attempt rides on it;
#   * IPQoS=none: OpenSSH's default DSCP marking is dropped by some networks and
#     VPNs, a known cause of exactly this mid-transfer stall;
#   * --timeout=120 turns a stall into an exit, and the loop resumes it (--partial
#     keeps a half-sent file); the master is reopened if the stall killed it.
set -uo pipefail

REMOTE="dpurizhansky@midway3.rcc.uchicago.edu"
DEST="/scratch/midway3/dpurizhansky/microbiome/"
SRC="$(cd "$(dirname "$0")" && pwd)/"
CTL="${HOME}/.ssh/cm-rcc-%C"
SSH_OPTS=(-o IPQoS=none -o ServerAliveInterval=15 -o ServerAliveCountMax=4
          -o ControlPath="${CTL}" -o ConnectTimeout=30)
RSH="ssh ${SSH_OPTS[*]} -o ControlMaster=no"

open_master() {
  if ssh "${SSH_OPTS[@]}" -O check "${REMOTE}" >/dev/null 2>&1; then return 0; fi
  echo ">> opening the connection to midway3 (password + Duo)"
  ssh "${SSH_OPTS[@]}" -o ControlMaster=yes -o ControlPersist=3h -fN "${REMOTE}" \
    && ssh "${SSH_OPTS[@]}" "${REMOTE}" "mkdir -p ${DEST}"
}

JOBS=(--exclude='.DS_Store' --exclude='__pycache__/' --exclude='.*.icloud'
      --exclude='*.ipynb' --exclude='*.pdf' --exclude='*.png' --exclude='*.pptx'
      --include='/CLAUDE.md' --include='/README.md' --include='/requirements.txt' --include='/*.sh'
      --include='/src/' --include='/src/**' --include='/experiments/' --include='/experiments/**'
      --include='/configs/' --include='/configs/**' --include='/tests/' --include='/tests/**'
      --include='/assets/' --include='/assets/metaphlan3_tree.nwk' --include='/assets/hmc_denovo_tree.nwk'
      --include='/docs/' --include='/docs/*.md'
      --include='/curatedMetagenomicData_output/' --include='/curatedMetagenomicData_output/*.parquet'
      --exclude='*')
REST=(--exclude='.DS_Store' --exclude='.*.icloud'
      --include='/thesis.tex' --include='/references.bib'
      --include='/thesis_assets/' --include='/thesis_assets/**'
      --include='/hmc_data/' --include='/hmc_data/taxonomic_table.csv.gz'
      --include='/hmc_data/sample_metadata.tsv' --include='/hmc_data/projects.csv'
      --include='/outputs/' --include='/outputs/**'
      --exclude='*')

push() {   # push <label> <rsync filter args...>
  local label="$1"; shift
  local attempt=1
  while :; do
    open_master || { echo "!! could not connect; check the password/Duo and rerun" >&2; return 1; }
    echo ">> ${label}: attempt ${attempt}"
    rsync -avzP -m --timeout=120 -e "${RSH}" "$@" "${SRC}" "${REMOTE}:${DEST}"
    case $? in
      0) echo ">> ${label}: done"; return 0 ;;
      10|12|30|35|255) attempt=$((attempt + 1)); echo "!! ${label}: link stalled, resuming in 10s"; sleep 10 ;;
      *) echo "!! ${label}: rsync failed (not a stall); stopping" >&2; return 1 ;;
    esac
  done
}

case "${1:-}" in
  jobs) push jobs "${JOBS[@]}" ;;
  rest) push rest "${REST[@]}" ;;
  all)  push jobs "${JOBS[@]}" && push rest "${REST[@]}" ;;
  *) echo "usage: $0 jobs|rest|all" >&2; exit 2 ;;
esac

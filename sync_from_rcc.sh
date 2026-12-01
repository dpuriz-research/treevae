#!/usr/bin/env bash
# Pull work done on RCC Midway3 back to this machine (the reverse of sync_to_rcc.sh).
#
#   ./sync_from_rcc.sh code     # src/, experiments/, configs/, tests/, top-level scripts and docs
#   ./sync_from_rcc.sh export   # deck + thesis: *.tex, presentation_assets/, overleaf_upload/, the zips
#   ./sync_from_rcc.sh scores   # outputs/: score and diagnostic files only (*.json, *.csv, *.tsv)
#   ./sync_from_rcc.sh all      # all three
#
# -u: a file that is NEWER here than on RCC is left alone, so local edits made
# since the last push are not overwritten. Same connection handling as
# sync_to_rcc.sh: one ssh master (one password + Duo), IPQoS=none, and a
# --timeout + resume loop for the mid-transfer stalls seen on this link.
set -uo pipefail

REMOTE="dpurizhansky@midway3.rcc.uchicago.edu"
SRC="/scratch/midway3/dpurizhansky/microbiome/"
DEST="$(cd "$(dirname "$0")" && pwd)/"
CTL="${HOME}/.ssh/cm-rcc-%C"
SSH_OPTS=(-o IPQoS=none -o ServerAliveInterval=15 -o ServerAliveCountMax=4
          -o ControlPath="${CTL}" -o ConnectTimeout=30)
RSH="ssh ${SSH_OPTS[*]} -o ControlMaster=no"

open_master() {
  if ssh "${SSH_OPTS[@]}" -O check "${REMOTE}" >/dev/null 2>&1; then return 0; fi
  echo ">> opening the connection to midway3 (password + Duo)"
  ssh "${SSH_OPTS[@]}" -o ControlMaster=yes -o ControlPersist=3h -fN "${REMOTE}"
}

COMMON=(--exclude='.DS_Store' --exclude='__pycache__/' --exclude='*.pyc' --exclude='*.tmp')
CODE=(--include='/CLAUDE.md' --include='/README.md' --include='/*.sh'
      --include='/src/***' --include='/experiments/***' --include='/configs/***' --include='/tests/***'
      --include='/docs/***' --exclude='*')
EXPORT=(--include='/*.tex' --include='/references.bib' --include='/*_updated_*.zip'
        --include='/presentation_assets/***' --include='/overleaf_upload/***' --exclude='*')
SCORES=(--include='/outputs/' --include='/outputs/**/' --include='/outputs/**.json'
        --include='/outputs/**.csv' --include='/outputs/**.tsv' --exclude='*')

pull() {   # pull <label> <rsync filter args...>
  local label="$1"; shift
  local attempt=1
  while :; do
    open_master || { echo "!! could not connect; check the password/Duo and rerun" >&2; return 1; }
    echo ">> ${label}: attempt ${attempt}"
    rsync -avzP -u -m --timeout=120 -e "${RSH}" "${COMMON[@]}" "$@" "${REMOTE}:${SRC}" "${DEST}"
    case $? in
      0) echo ">> ${label}: done"; return 0 ;;
      10|12|30|35|255) attempt=$((attempt + 1)); echo "!! ${label}: link stalled, resuming in 10s"; sleep 10 ;;
      *) echo "!! ${label}: rsync failed (not a stall); stopping" >&2; return 1 ;;
    esac
  done
}

case "${1:-}" in
  code)   pull code "${CODE[@]}" ;;
  export) pull export "${EXPORT[@]}" ;;
  scores) pull scores "${SCORES[@]}" ;;
  all)    pull code "${CODE[@]}" && pull export "${EXPORT[@]}" && pull scores "${SCORES[@]}" ;;
  *) echo "usage: $0 code|export|scores|all" >&2; exit 2 ;;
esac

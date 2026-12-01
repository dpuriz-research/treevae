# Shared by sync_to_dsi.sh and sync_from_dsi.sh (sourced, not run).
#
# Why this exists: a sync is several ssh connections (a mkdir, then one rsync
# per stage), each authenticating separately and none with a keepalive, so a
# single network blip killed the transfer with
#   rsync: connection unexpectedly closed ... (code 12)
# and nothing retried it. Observed 2026-10-24, twice in a row.
#
#   * ONE multiplexed ssh connection (ControlMaster): you authenticate once and
#     every later ssh/rsync in the script -- and in the next 15 minutes --
#     rides on it.
#   * keepalives, so an idle-looking link (rsync checksumming) is not dropped.
#   * rsync_retry: reruns rsync on TRANSPORT failures only (exit 10/12/30/35/
#     255), and stops at once on "Disk quota exceeded" (also exit 12). rsync resumes where it stopped -- finished files are skipped and
#     --partial (from -P) keeps a half-sent one -- so a retry costs seconds.
#     Any other exit status (e.g. 23, a missing remote path) is returned as is.
#   * dsi_diagnose: after a final failure, checks the two causes that look
#     identical from here: the network, and a full disk/quota on DSI.
#
# RSYNC=/path/to/rsync overrides the binary (macOS ships rsync 2.6.9 from 2006;
# a 3.x from conda or Homebrew is faster but not required).

REMOTE_USER="${REMOTE_USER:-dpurizhansky}"
REMOTE_HOST="${REMOTE_HOST:-login.ds.uchicago.edu}"
RSYNC_BIN="${RSYNC:-rsync}"
SYNC_RETRIES="${SYNC_RETRIES:-5}"

SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=${HOME}/.ssh/cm-dsi-%C"
          -o ControlPersist=15m -o ServerAliveInterval=15
          -o ServerAliveCountMax=8 -o ConnectTimeout=30)
RSYNC_RSH="ssh ${SSH_OPTS[*]}"

dsi_ssh() { ssh "${SSH_OPTS[@]}" "${REMOTE_USER}@${REMOTE_HOST}" "$@"; }

rsync_retry() {   # rsync_retry <rsync args...>
  local attempt=1 rc wait errf
  errf=$(mktemp -t dsi_rsync_err.XXXXXX)
  while :; do
    rc=0
    # stderr is captured (and replayed) so a FULL DISK can be told apart from a
    # dropped connection: both end in exit 12, but only one is worth retrying.
    "${RSYNC_BIN}" -e "${RSYNC_RSH}" --timeout=300 "$@" 2>"${errf}" || rc=$?
    cat "${errf}" >&2
    if grep -qE "Disk quota exceeded|No space left on device" "${errf}"; then
      echo "!! DSI reports a FULL DISK / QUOTA -- retrying cannot help; free space there first" >&2
      rm -f "${errf}"
      return 122
    fi
    case "${rc}" in
      0) rm -f "${errf}"; return 0 ;;
      10|12|30|35|255)
        if [ "${attempt}" -ge "${SYNC_RETRIES}" ]; then
          echo "!! rsync still failing after ${attempt} attempts (exit ${rc})" >&2
          rm -f "${errf}"; return "${rc}"
        fi
        wait=$((10 * attempt))
        echo "!! connection dropped (rsync exit ${rc}); retry ${attempt}/$((SYNC_RETRIES - 1)) in ${wait}s -- it resumes where it stopped" >&2
        # Keep a healthy shared connection (no new password prompt); only clear
        # a dead one, which would otherwise make the retry fail instantly.
        if ! ssh "${SSH_OPTS[@]}" -O check "${REMOTE_USER}@${REMOTE_HOST}" >/dev/null 2>&1; then
          ssh "${SSH_OPTS[@]}" -O exit "${REMOTE_USER}@${REMOTE_HOST}" >/dev/null 2>&1 || true
        fi
        sleep "${wait}"
        attempt=$((attempt + 1)) ;;
      *) rm -f "${errf}"; return "${rc}" ;;
    esac
  done
}

dsi_diagnose() {
  echo >&2
  echo "== diagnosing: is it the network, or a full disk on DSI?" >&2
  if ! dsi_ssh 'echo "ssh: ok"; df -h "$HOME" | tail -n 2; quota -s 2>/dev/null || true' >&2; then
    echo "   ssh itself fails: network / VPN / login node. Try again in a few minutes," >&2
    echo "   or check you can log in interactively: ssh ${REMOTE_USER}@${REMOTE_HOST}" >&2
    return
  fi
  echo "   If Use% is ~100%, or a quota line is at its limit, the disk is full:" >&2
  echo "   free space on DSI (e.g. old outputs/ roots already pulled back) and rerun." >&2
  echo "   Otherwise it was the network: rerun, it resumes where it stopped." >&2
}

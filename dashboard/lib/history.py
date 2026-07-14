"""Persistent run history for the C2ST / MMD² tools.

Streamlit reruns the whole script on ANY widget change, and both tools compute
their result inside an ``if st.button(...)`` block — so a result rendered inline
vanishes the moment the user tweaks a setting. This module keeps every run's key
statistics + settings in an append-only on-disk log (and the in-session list), so
results ACCUMULATE across setting changes and even process restarts rather than
being killed. Each tool records a compact row per run and renders the growing
history in an always-present expander.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from lib import paths

_HIST_DIR = paths.ROOT / ".dashboard_run_history"
MAX_RUNS = 10                    # keep only the 10 most-recent runs per kind


def _file(kind: str) -> Path:
    _HIST_DIR.mkdir(exist_ok=True)
    return _HIST_DIR / f"{kind}.jsonl"


def record(kind: str, entry: dict) -> None:
    """Append one run record (settings + key stats) to the persistent history,
    then auto-prune to the ``MAX_RUNS`` most-recent (oldest dropped). ``kind`` is
    'c2st' or 'mmd'. A leading timestamp is added; values are JSON-serialised
    (``default=str``). Disk failures are swallowed so a read-only FS never breaks
    the tool."""
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}
    rows = (load(kind) + [entry])[-MAX_RUNS:]        # keep newest MAX_RUNS
    st.session_state[f"_hist_{kind}"] = rows
    try:
        with open(_file(kind), "w") as fh:           # rewrite trimmed history
            for r in rows:
                fh.write(json.dumps(r, default=str) + "\n")
    except Exception:                                            # pragma: no cover
        pass


def load(kind: str) -> list[dict]:
    """All persisted records for ``kind`` (from disk), oldest first."""
    f = _file(kind)
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:                                        # pragma: no cover
            pass
    return out


def render(kind: str, title: str = "Run history") -> None:
    """Always-present expander showing accumulated runs (newest first) with a CSV
    download + a clear button. Rendering this unconditionally (outside the button
    block) is what makes past results survive a settings change."""
    rows = load(kind)
    with st.expander(f"📜 {title} — {len(rows)}/{MAX_RUNS} run(s) saved", expanded=False):
        st.caption(f"Every C2ST / MMD² run is saved here with its settings and key "
                   f"stats, so changing a setting never discards past results "
                   f"(persists across dashboard restarts too). Auto-pruned to the "
                   f"{MAX_RUNS} most-recent runs.")
        if not rows:
            st.info("No runs yet.")
            return
        df = pd.DataFrame(rows)
        df = df.drop(columns=[c for c in df.columns if c.startswith("_")],
                     errors="ignore").iloc[::-1].reset_index(drop=True)
        st.dataframe(df, use_container_width=True)
        c1, c2 = st.columns(2)
        c1.download_button("⬇ Download history (CSV)", df.to_csv(index=False),
                           file_name=f"{kind}_history.csv", key=f"{kind}_hist_dl")
        if c2.button("🗑 Clear history", key=f"{kind}_hist_clear"):
            try:
                _file(kind).unlink(missing_ok=True)
            except Exception:                                    # pragma: no cover
                pass
            st.session_state.pop(f"_hist_{kind}", None)
            st.rerun()

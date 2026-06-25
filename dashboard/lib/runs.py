"""Discover training runs (training_history.csv) and evaluation image folders."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from .paths import OUTPUTS_DIR

# trailing  _YYYYMMDD-HHMMSS  produced by experiments/rerun_evals.py
_TS_RE = re.compile(r"^(?P<name>.+)_(?P<ts>\d{8}-\d{6})$")


@st.cache_data(show_spinner=False)
def find_runs(_outputs: str = str(OUTPUTS_DIR)) -> list[dict]:
    """Every directory under outputs/ that holds a training_history.csv."""
    root = Path(_outputs)
    runs = []
    if not root.exists():
        return runs
    for hist in sorted(root.rglob("training_history.csv")):
        d = hist.parent
        runs.append(dict(name=str(d.relative_to(root)), path=str(d),
                         history=str(hist),
                         mtime=hist.stat().st_mtime))
    return runs


@st.cache_data(show_spinner=False)
def load_history(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def find_image_dirs(_outputs: str = str(OUTPUTS_DIR)) -> dict[str, list[str]]:
    """Map every dir containing PNGs -> sorted list of PNG paths."""
    root = Path(_outputs)
    out: dict[str, list[str]] = {}
    if not root.exists():
        return out
    for png in root.rglob("*.png"):
        key = str(png.parent.relative_to(root))
        out.setdefault(key, []).append(str(png))
    for k in out:
        out[k] = sorted(out[k])
    return dict(sorted(out.items()))


@st.cache_data(show_spinner=False)
def find_csvs(_dir: str) -> list[str]:
    return sorted(str(p) for p in Path(_dir).glob("*.csv"))


def group_eval_dirs(img_dirs: dict[str, list[str]]) -> dict[str, list[dict]]:
    """Group timestamped eval folders by their eval *name*.

    ``img_dirs`` is the {folder_rel: [png paths]} map from :func:`find_image_dirs`.
    A folder whose leaf matches ``<name>_<YYYYMMDD-HHMMSS>`` (written by
    ``experiments/rerun_evals.py``) is grouped under ``<parent>/<name>``; folders
    without that suffix (older / one-off eval runs) fall back to the newest PNG's
    file mtime as their timestamp, so every version always has a real timestamp to
    sort and display by — not just the rerun_evals.py ones.

    Returns ``{group_key: [{folder, ts, label, images}, …]}``.
    """
    groups: dict[str, list[dict]] = {}
    for folder, images in img_dirs.items():
        parent, _, leaf = folder.rpartition("/")
        m = _TS_RE.match(leaf)
        if m:
            name, ts = m.group("name"), m.group("ts")
            key = f"{parent}/{name}" if parent else name
            label = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}:{ts[13:]}"
        else:
            key = folder
            mtime = max((Path(p).stat().st_mtime for p in images), default=None)
            if mtime is None:
                ts, label = None, "(unknown)"
            else:
                dt = datetime.fromtimestamp(mtime)
                ts = dt.strftime("%Y%m%d-%H%M%S")
                label = dt.strftime("%Y-%m-%d %H:%M:%S") + " (file time)"
        groups.setdefault(key, []).append(
            dict(folder=folder, ts=ts, label=label, images=images))
    for key in groups:
        # newest first: real timestamps sort high; unknown ones sink to bottom
        groups[key].sort(key=lambda v: v["ts"] or "", reverse=True)
    return dict(sorted(groups.items()))

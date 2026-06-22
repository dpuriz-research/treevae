"""Discover training runs (training_history.csv) and evaluation image folders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from .paths import OUTPUTS_DIR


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

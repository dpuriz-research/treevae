"""Named, on-disk filter presets ("a set of filters") reusable across pages.

A preset is a small JSON sidecar capturing whichever Streamlit ``session_state``
widget keys a page's filter/batch controls use (metadata column + values,
disease one-hot, batch selection/sort/top-N, ...). Presets are namespaced by
``source`` (e.g. "cmd" / "hmc") since the two sources have different metadata
columns/values, so a preset saved for one wouldn't apply cleanly to the other.
Mirrors the sidecar-file pattern in :mod:`jobs` so presets survive both
dashboard reruns and a full Streamlit restart.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .paths import OUTPUTS_DIR

FILTERS_DIR = OUTPUTS_DIR / ".dashboard_filters"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()) or "preset"


def _path(source: str, name: str) -> Path:
    return FILTERS_DIR / f"{_safe(source)}__{_safe(name)}.json"


def list_presets(source: str) -> list[str]:
    """Saved preset names for ``source``, newest first."""
    if not FILTERS_DIR.exists():
        return []
    prefix = f"{_safe(source)}__"
    paths = sorted(FILTERS_DIR.glob(f"{prefix}*.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.stem[len(prefix):] for p in paths]


def save_preset(source: str, name: str, spec: dict) -> None:
    FILTERS_DIR.mkdir(parents=True, exist_ok=True)
    _path(source, name).write_text(json.dumps(spec, indent=2, default=str))


def load_preset(source: str, name: str) -> dict:
    return json.loads(_path(source, name).read_text())


def delete_preset(source: str, name: str) -> None:
    p = _path(source, name)
    if p.exists():
        p.unlink()

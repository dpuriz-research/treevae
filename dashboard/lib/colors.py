"""Batch-hue + variable-shade colour mapping for scatter "Colour by" pickers.

When colouring points by a secondary variable (disease, age_category, ...) while
batch is still the dominant visual grouping, this gives every batch its own hue
and distinguishes the secondary variable's levels by lightness within that hue —
so the batch clusters visible in a plain "colour by batch" plot stay recognisable
even when colouring by something else. This is opt-in (a checkbox next to the
"Colour by" picker); the default plain discrete palette is always still available.
"""

from __future__ import annotations

import colorsys
import hashlib

import numpy as np
import pandas as pd

_GOLDEN_ANGLE = 0.6180339887498949  # even hue spacing that avoids cycling repeats


def _stable_hue(label: str) -> float:
    """Stable hue in [0, 1) for a category label."""
    digest = hashlib.sha256(str(label).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return (bucket + _GOLDEN_ANGLE) % 1.0


def stable_discrete_colors(vals, sat: float = 0.62,
                           light: float = 0.52) -> dict[str, str]:
    """Deterministic label -> hex colour map.

    Plotly's default discrete colours are assigned by the order of categories in
    the current data. When a dashboard plot adds more batches, that order can
    change and existing batches get recoloured. This maps each label directly to
    a colour, so adding/removing categories leaves the others unchanged.
    """
    labels = pd.Series(vals).astype(str).dropna().unique()
    cmap: dict[str, str] = {}
    for lab in labels:
        r, g, b = colorsys.hls_to_rgb(_stable_hue(lab), light, sat)
        cmap[str(lab)] = "#{:02x}{:02x}{:02x}".format(
            int(r * 255), int(g * 255), int(b * 255))
    return cmap


def batch_shade_colors(batch_vals, var_vals, sat: float = 0.62
                       ) -> tuple[np.ndarray, dict[str, str], list[str]]:
    """(combined_labels, label -> hex colour map, legend order).

    ``combined_labels[i] == f"{batch_vals[i]} · {var_vals[i]}"``. Every distinct
    batch gets one hue (golden-angle spaced around the wheel); the distinct
    ``var_vals`` seen *within* that batch are mapped to evenly-spaced lightness
    levels (dark -> light) in that hue, so same-batch labels render as shades of
    one colour family.
    """
    batch_vals = pd.Series(batch_vals).astype(str).values
    var_vals = pd.Series(var_vals).astype(str).values
    batches = sorted(pd.unique(batch_vals))
    hues = {b: _stable_hue(b) for b in batches}

    color_map: dict[str, str] = {}
    order: list[str] = []
    for b in batches:
        levels = sorted(pd.unique(var_vals[batch_vals == b]))
        n = len(levels)
        for j, v in enumerate(levels):
            light = 0.5 if n == 1 else 0.30 + 0.45 * (j / (n - 1))
            r, g, bl = colorsys.hls_to_rgb(hues[b], light, sat)
            label = f"{b} · {v}"
            color_map[label] = "#{:02x}{:02x}{:02x}".format(
                int(r * 255), int(g * 255), int(bl * 255))
            order.append(label)

    labels = np.array([f"{b} · {v}" for b, v in zip(batch_vals, var_vals)])
    return labels, color_map, order

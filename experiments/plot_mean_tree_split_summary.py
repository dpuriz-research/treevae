#!/usr/bin/env python
"""Plot the Healthy 12+ CMD batch-mean posterior tree-fit summary.

This is deliberately a compact companion to the full tree report: every dot is
one study batch and the two metrics compare posterior mean leaf/clade
probabilities with the corresponding real batch mean.  It is intended for the
research slides, where a 138-leaf tree is not legible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = (
    ROOT
    / "outputs/playground/healthy_age12plus_cmd_allbatches_alltaxa_tree_ltn_beta025_lowrank"
    / "notebook_mean_tree_splits_by_batch/batch_mean_tree_fit_summary.csv"
)
DEFAULT_OUTPUT = ROOT / "docs/deck_assets/fig_healthy12plus_alltaxa_mean_tree_splits.png"


def paired_panel(ax, values: pd.DataFrame, ltn_column: str, dtm_column: str, ylabel: str, *, log: bool) -> None:
    """Show matched per-batch LTN/DTM errors, with no over-weighting by batch size."""
    rng = np.random.default_rng(42)
    x_ltn = rng.normal(0, 0.025, len(values))
    x_dtm = rng.normal(1, 0.025, len(values))
    for left, right, xl, xd in zip(values[ltn_column], values[dtm_column], x_ltn, x_dtm):
        ax.plot([xl, xd], [left, right], color="#C6CCD4", linewidth=0.7, zorder=1)
    ax.scatter(x_ltn, values[ltn_column], color="#E69F00", edgecolor="white", linewidth=0.35,
               s=24, alpha=0.9, label="LTN", zorder=2)
    ax.scatter(x_dtm, values[dtm_column], color="#377EB8", edgecolor="white", linewidth=0.35,
               s=24, alpha=0.9, label="DTM", zorder=2)
    for xpos, column, color in ((0, ltn_column, "#E69F00"), (1, dtm_column, "#377EB8")):
        mean = values[column].mean()
        ax.hlines(mean, xpos - 0.16, xpos + 0.16, color=color, linewidth=2.5, zorder=3)
        ax.text(xpos, mean, f"  mean {mean:.4f}", va="center", ha="left", fontsize=8, color=color)
    ax.set_xticks([0, 1], ["LTN", "DTM"])
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    values = pd.read_csv(args.input)
    required = {
        "LTN_mean_tree_clade_mae", "DTM_mean_tree_clade_mae",
        "LTN_mean_tree_bray", "DTM_mean_tree_bray",
    }
    missing = required.difference(values.columns)
    if missing:
        raise ValueError(f"Missing columns in {args.input}: {sorted(missing)}")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), constrained_layout=True)
    paired_panel(
        axes[0], values, "LTN_mean_tree_clade_mae", "DTM_mean_tree_clade_mae",
        "Mean absolute clade-probability error", log=True,
    )
    paired_panel(
        axes[1], values, "LTN_mean_tree_bray", "DTM_mean_tree_bray",
        "Bray–Curtis to real batch mean", log=False,
    )
    fig.suptitle(
        "Healthy 12+ CMD: posterior mean tree fit by study batch",
        fontsize=15, fontweight="bold", y=1.02,
    )
    fig.text(
        0.5, -0.03,
        f"All qualifying taxa (K=138); {len(values)} batches; each linked pair is one batch. Lower is better.",
        ha="center", fontsize=10,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()

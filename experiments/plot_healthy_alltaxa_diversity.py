#!/usr/bin/env python
"""Summarise matched LTN/DTM prior diversity on Healthy 12+ CMD, all taxa.

The input is the evaluator's per-batch output.  Every displayed point is a
study batch, so large studies cannot dominate the presentation.  The same real
reference is used for both models.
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
RUN_ROOT = ROOT / "outputs/playground"
LTN_DIR = RUN_ROOT / "healthy_age12plus_cmd_allbatches_alltaxa_tree_ltn_beta025_lowrank/notebook_evaluation_prior"
DTM_DIR = RUN_ROOT / "healthy_age12plus_cmd_allbatches_alltaxa_dtm_beta025/notebook_evaluation_prior"
DEFAULT_OUTPUT = ROOT / "docs/deck_assets/fig_healthy12plus_alltaxa_alpha_beta.png"
K_TAXA = 138
COLORS = {"LTN": "#E69F00", "DTM": "#377EB8"}


def equal_axis(ax, values: list[np.ndarray], label: str) -> None:
    lo = min(float(np.min(value)) for value in values)
    hi = max(float(np.max(value)) for value in values)
    pad = max((hi - lo) * 0.07, 0.02)
    lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], "--", color="#667085", linewidth=1.1, zorder=0)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=f"Real {label}", ylabel=f"Generated {label}")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)


def annotate(ax, lines: list[str]) -> None:
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#D0D5DD", "alpha": 0.94})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ltn-dir", type=Path, default=LTN_DIR)
    parser.add_argument("--dtm-dir", type=Path, default=DTM_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--title", default="Healthy 12+ CMD",
                         help="cohort label used in the figure suptitle")
    parser.add_argument("--k-taxa", type=int, default=K_TAXA,
                         help="taxon count for this cohort (zero-fraction denominator + caption)")
    args = parser.parse_args()
    k_taxa = args.k_taxa

    ltn_alpha = pd.read_csv(args.ltn_dir / "alpha_by_batch.csv")
    dtm_alpha = pd.read_csv(args.dtm_dir / "alpha_by_batch.csv")
    ltn_beta = pd.read_csv(args.ltn_dir / "beta_by_batch.csv")
    dtm_beta = pd.read_csv(args.dtm_dir / "beta_by_batch.csv")
    alpha = ltn_alpha[["batch", "real_richness", "gen_richness"]].merge(
        dtm_alpha[["batch", "real_richness", "gen_richness"]], on="batch", suffixes=("_ltn", "_dtm"), validate="one_to_one"
    )
    beta = ltn_beta[["batch", "bc_real_real", "bc_real_gen"]].merge(
        dtm_beta[["batch", "bc_real_real", "bc_real_gen"]], on="batch", suffixes=("_ltn", "_dtm"), validate="one_to_one"
    )
    if not np.allclose(alpha.real_richness_ltn, alpha.real_richness_dtm):
        raise ValueError("LTN and DTM evaluations do not share their real batch reference.")
    if not np.allclose(beta.bc_real_real_ltn, beta.bc_real_real_dtm):
        raise ValueError("LTN and DTM beta evaluations do not share their real batch reference.")

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8))
    for model, generated_col in (("LTN", "gen_richness_ltn"), ("DTM", "gen_richness_dtm")):
        axes[0].scatter(alpha.real_richness_ltn, alpha[generated_col], color=COLORS[model],
                        s=34, alpha=0.85, edgecolor="white", linewidth=0.4, label=model)
    equal_axis(axes[0], [alpha.real_richness_ltn, alpha.gen_richness_ltn, alpha.gen_richness_dtm], "mean richness")
    axes[0].set_title("Alpha: richness", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=False)
    annotate(axes[0], [
        f"LTN mean |error|: {np.abs(alpha.real_richness_ltn - alpha.gen_richness_ltn).mean():.1f} taxa",
        f"DTM mean |error|: {np.abs(alpha.real_richness_ltn - alpha.gen_richness_dtm).mean():.1f} taxa",
    ])

    real_zero = 1 - alpha.real_richness_ltn / k_taxa
    ltn_zero = 1 - alpha.gen_richness_ltn / k_taxa
    dtm_zero = 1 - alpha.gen_richness_dtm / k_taxa
    for model, generated in (("LTN", ltn_zero), ("DTM", dtm_zero)):
        axes[1].scatter(real_zero, generated, color=COLORS[model], s=34, alpha=0.85,
                        edgecolor="white", linewidth=0.4, label=model)
    equal_axis(axes[1], [real_zero, ltn_zero, dtm_zero], "mean zero fraction")
    axes[1].set_title("Alpha: sparsity", fontweight="bold")
    annotate(axes[1], [f"Zero fraction = 1 − richness / {k_taxa}", "Same generated count draws as richness panel"])

    for model, generated_col in (("LTN", "bc_real_gen_ltn"), ("DTM", "bc_real_gen_dtm")):
        axes[2].scatter(beta.bc_real_real_ltn, beta[generated_col], color=COLORS[model], s=34,
                        alpha=0.85, edgecolor="white", linewidth=0.4, label=model)
    equal_axis(axes[2], [beta.bc_real_real_ltn, beta.bc_real_gen_ltn, beta.bc_real_gen_dtm], "within-batch Bray–Curtis")
    axes[2].set_title("Beta: Bray–Curtis distance", fontweight="bold")
    annotate(axes[2], [
        f"LTN mean excess: {(beta.bc_real_gen_ltn - beta.bc_real_real_ltn).mean():+.3f}",
        f"DTM mean excess: {(beta.bc_real_gen_dtm - beta.bc_real_real_dtm).mean():+.3f}",
    ])

    # Fixed margins keep the figure title separate from the three panel titles
    # when the PNG is scaled down inside a Beamer frame.
    fig.subplots_adjust(left=0.055, right=0.99, top=0.78, bottom=0.20, wspace=0.30)
    fig.suptitle(f"{args.title}: prior-generation diversity by study batch", fontsize=16, fontweight="bold", y=0.96)
    fig.text(0.5, 0.035, f"All qualifying taxa (K={k_taxa}); {len(alpha)} batches; 50–150 real/generated samples per batch; diagonal = calibrated.",
             ha="center", fontsize=9.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()

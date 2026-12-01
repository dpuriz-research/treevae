#!/usr/bin/env python
"""Plot matched gate-off/on alpha- and beta-diversity calibration.

The four pairs use the same Healthy 12+ CMD cohort and the same model settings
within each pair.  No model fitting or sample generation occurs here; the
script reads the evaluator's existing prior-sampling CSV outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RUN_ROOT = ROOT / "outputs/playground"
DEFAULT_OUTPUT = ROOT / "docs/deck_assets/fig_gate_alpha_beta_tradeoff.png"
PAIRS = [
    ("0ce3a54d5e", "full covariance, latent dim 2, $\\beta$ cap 0.25"),
    ("ff51a22c17", "full covariance, latent dim 2, $\\beta$ cap 1"),
    ("8d012d2631", "low-rank covariance, latent dim 16, 10-study subset"),
    ("91cd4ea530", "low-rank covariance, latent dim 16, 16-study subset"),
]
COLORS = ["#285B86", "#4C78A8", "#E69F00", "#C66A2B"]
MATCH_KEYS = (
    "beta", "latent_dim", "psi_cov", "psi_hetero", "count_depth", "seed",
    "epochs", "kl_warmup", "hidden", "n_layers", "uz_type",
)


def run_dir(run_hash: str, gated: bool) -> Path:
    stem = "healthy_age12plus_cmd_allbatches_tree_ltn_"
    if gated:
        stem += "decoder_mask_zi_"
    return RUN_ROOT / f"{stem}all_batches_{run_hash}"


def read_pair(run_hash: str) -> tuple[tuple[float, float], tuple[float, float]]:
    summaries = []
    configs = []
    references = []
    for gated in (False, True):
        directory = run_dir(run_hash, gated)
        configs.append(json.loads((directory / "notebook_config.json").read_text()))
        evaluation = directory / "notebook_evaluation_prior"
        alpha = pd.read_csv(evaluation / "alpha_by_batch.csv")
        beta = pd.read_csv(evaluation / "beta_by_batch.csv")
        if set(alpha.batch) != set(beta.batch):
            raise ValueError(f"Alpha/beta batches differ in {evaluation}")
        summaries.append((
            float(np.abs(alpha.gen_richness - alpha.real_richness).mean()),
            float(np.abs(beta.bc_real_gen - beta.bc_real_real).mean()),
        ))
        references.append((
            alpha.set_index("batch").real_richness.sort_index(),
            beta.set_index("batch").bc_real_real.sort_index(),
        ))

    for key in MATCH_KEYS:
        if configs[0].get(key) != configs[1].get(key):
            raise ValueError(f"Gate pair {run_hash} is not matched on {key}")
    if not np.allclose(references[0][0], references[1][0]):
        raise ValueError(f"Gate pair {run_hash} does not share the real richness reference")
    if not np.allclose(references[0][1], references[1][1]):
        raise ValueError(f"Gate pair {run_hash} does not share the real Bray-Curtis reference")
    return summaries[0], summaries[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    values = [(label, *read_pair(run_hash)) for run_hash, label in PAIRS]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    panels = [
        (0, "Alpha: richness calibration", "Mean absolute richness error\n(taxa per study)"),
        (1, "Beta: Bray-Curtis calibration", "Mean absolute Bray-Curtis gap\n$|d_{real,gen}-d_{real,real}|$"),
    ]
    for ax, (metric_idx, title, ylabel) in zip(axes, panels):
        for color, (label, off, on) in zip(COLORS, values):
            y = [off[metric_idx], on[metric_idx]]
            ax.plot([0, 1], y, color=color, linewidth=2.0, alpha=0.80, label=label)
            ax.scatter([0, 1], y, color=color, s=55, edgecolor="white", linewidth=0.7, zorder=3)
        ax.set_xticks([0, 1], ["gate OFF", "gate ON"])
        ax.set_xlim(-0.22, 1.22)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.24)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.875), fontsize=9.5)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.72, bottom=0.18, wspace=0.28)
    fig.suptitle("Healthy 12+ CMD: matched prior-sampling effect of the zero gate",
                 fontsize=15.5, fontweight="bold", y=0.97)
    fig.text(0.5, 0.035,
             "Four matched model pairs; each value averages study-level errors across 32 batches. Lower is better.",
             ha="center", fontsize=9.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()

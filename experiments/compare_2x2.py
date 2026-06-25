#!/usr/bin/env python
"""
compare_2x2.py — Combine two compare_treefree runs into a 2×2 view:
    {fixed, random_effect} batch mode  ×  {Tree VAE, Tree-free} likelihood.

Reads comparison_seeds_raw.csv from a fixed-mode run and a random-effect run
(both must be on the SAME cohort) and reports, per metric, all four cells with
mean ± std over seeds, plus a small-multiples bar figure (tree=green, flat=red).

Usage:
    python experiments/compare_2x2.py \
        --fixed outputs/treevae/compare_treefree_fixed \
        --re    outputs/treevae/compare_treefree_re
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df   # noqa: E402
TREE_C, FLAT_C = "#2ca02c", "#d62728"


def _load(run_dir, mode):
    df = pd.read_csv(ROOT / run_dir / "comparison_seeds_raw.csv")
    df["mode"] = mode
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", required=True, help="fixed-mode compare run dir")
    ap.add_argument("--re", required=True, help="random-effect compare run dir")
    ap.add_argument("--out-dir", default="outputs/treevae/compare_2x2")
    args = ap.parse_args()
    out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
    log, logfile = setup_logging("compare_2x2")
    log_context(log, args=vars(args))

    df = pd.concat([_load(args.fixed, "fixed"), _load(args.re, "random_effect")],
                   ignore_index=True)
    metrics = [c for c in df.columns if c not in ("model", "seed", "mode")]
    groups = [("fixed", "Tree VAE"), ("fixed", "Tree-free"),
              ("random_effect", "Tree VAE"), ("random_effect", "Tree-free")]
    labels = ["fixed·tree", "fixed·flat", "RE·tree", "RE·flat"]

    def cell(mode, model, m):
        return df[(df["mode"] == mode) & (df["model"] == model)][m].values

    # ── table ───────────────────────────────────────────────────────────────────
    rows = []
    for m in metrics:
        row = {"metric": m}
        for (mode, model), lab in zip(groups, labels):
            v = cell(mode, model, m)
            row[lab] = f"{v.mean():.4f}±{v.std():.4f}"
        rows.append(row)
    tab = pd.DataFrame(rows)
    stamp_df(tab).to_csv(out / "summary_2x2.csv", index=False)
    print(tab.to_string(index=False))

    # ── factor effects (averaged win-rate across metrics, oriented by arrow) ─────
    def better(m, a, b):
        if "→0.5" in m: return abs(a - 0.5) < abs(b - 0.5)
        if "(↓)" in m:  return a < b
        return a > b
    tree_wins = re_wins = n = 0
    for m in metrics:
        for mode in ("fixed", "random_effect"):
            t, f = cell(mode, "Tree VAE", m).mean(), cell(mode, "Tree-free", m).mean()
            tree_wins += better(m, t, f); n += 1
    for m in metrics:
        for model in ("Tree VAE", "Tree-free"):
            fx, rr = cell("fixed", model, m).mean(), cell("random_effect", model, m).mean()
            re_wins += better(m, rr, fx)
    print(f"\nTree better than flat (mean over seeds): {tree_wins}/{n} metric×mode cells")
    print(f"Random-effect better than fixed:         {re_wins}/{n} metric×model cells")

    # ── small-multiples bar figure ──────────────────────────────────────────────
    ncol = 4; nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow), squeeze=False)
    for ax, m in zip(axes.ravel(), metrics):
        means = [cell(md, ml, m).mean() for md, ml in groups]
        stds  = [cell(md, ml, m).std() for md, ml in groups]
        cols  = [TREE_C if ml == "Tree VAE" else FLAT_C for _, ml in groups]
        ax.bar(range(4), means, yerr=stds, capsize=3, color=cols, alpha=.85)
        ax.set_xticks(range(4)); ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        ax.set_title(m, fontsize=9)
    for ax in axes.ravel()[len(metrics):]:
        ax.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=TREE_C, label="Tree VAE"),
                        Patch(color=FLAT_C, label="Tree-free")],
               loc="upper right", ncol=2)
    fig.suptitle("2×2: batch mode (fixed / random-effect) × likelihood (tree / tree-free) — "
                 "mean ± std over seeds", y=1.0, fontsize=13)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "summary_2x2.png", dpi=130, bbox_inches="tight")
    print(f"\n[compare] wrote summary_2x2.csv and summary_2x2.png to {out}")


if __name__ == "__main__":
    main()

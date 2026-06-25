#!/usr/bin/env python
"""
summary_figure.py — One consolidated figure across all evaluation tiers.

Reads the CSVs produced by evaluate_suite.py (fidelity), evaluate_downstream.py
(within-study AUPRC augmentation) and evaluate_crossstudy.py (cross-study LODO),
and assembles a single 2×3 summary comparing the three generators
(Tree VAE / tree-free / MB-GAN):

  row 1 — FIDELITY: headline "lower-is-better" metrics on cMD and HMC, plus a
          sparsity-realism panel (generated vs real zero fraction).
  row 2 — UTILITY: mean Δ vs no-augmentation (over classifiers) for within-study
          AUPRC (IBD, CRC) and cross-study AUPRC / AUROC (CRC, adenoma, IBD).

Usage:
    python experiments/summary_figure.py --out outputs/treevae/eval/summary_figure.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df   # noqa: E402
ORDER = ["tree", "flat", "mbgan"]
NICE = {"tree": "Tree VAE", "flat": "Tree-free", "mbgan": "MB-GAN"}
COL = {"tree": "#2ca02c", "flat": "#d62728", "mbgan": "#9467bd"}


def _read(p):
    p = ROOT / p
    return pd.read_csv(p) if p.exists() else None


def fidelity_vals(df, metric):
    """value per model_type for a fidelity metric (substring match on column)."""
    col = next(c for c in df.columns if c.startswith(metric))
    return {r["model_type"]: r[col] for _, r in df.iterrows()}


def delta_over_clf(df, value_col):
    """mean over classifiers of (condition - none) per model_type."""
    base = df[df.condition == "none"].set_index("classifier")[value_col]
    out = {}
    for mt in ORDER:
        sub = df[df.condition == mt]
        if sub.empty:
            continue
        d = sub.set_index("classifier")[value_col] - base
        out[mt] = d.mean()
    return out


def grouped_bars(ax, groups, data, title, ylabel, hline=None, baseline0=False):
    """groups: list of x labels; data: {model_type: [vals per group]}."""
    n = len(ORDER); x = np.arange(len(groups)); w = 0.8 / n
    for i, mt in enumerate(ORDER):
        if mt not in data:
            continue
        ax.bar(x + i * w, data[mt], w, color=COL[mt], alpha=.85)
    ax.set_xticks(x + w * (n - 1) / 2); ax.set_xticklabels(groups, fontsize=8)
    ax.set_title(title, fontsize=10); ax.set_ylabel(ylabel, fontsize=8)
    if hline is not None:
        ax.axhline(hline, color="k", ls="--", lw=1)
    if baseline0:
        ax.axhline(0, color="k", lw=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/treevae/eval/summary_figure.png")
    args = ap.parse_args()
    log, logfile = setup_logging("summary_figure")
    log_context(log, args=vars(args))

    fid_cmd = _read("outputs/treevae/eval/fidelity_cmd/fidelity_suite.csv")
    fid_hmc = _read("outputs/treevae/eval/fidelity_hmc/fidelity_suite.csv")
    dn_ibd  = _read("outputs/treevae/eval/downstream_ibd/downstream_summary.csv")
    dn_crc  = _read("outputs/treevae/eval/downstream_crc/downstream_summary.csv")
    cs = {d: _read(f"outputs/treevae/eval/crossstudy_{d}/crossstudy_summary.csv")
          for d in ["crc", "adenoma", "ibd"]}

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # ── row 1: FIDELITY ────────────────────────────────────────────────────────
    fid_metrics = ["MMD2_clr", "BC_gap", "Aitchison_gap", "C2ST_acc"]
    fid_labels  = ["MMD²", "BC gap", "Aitch. gap", "|C2ST−.5|"]
    for ax, (df, name) in zip(axes[0][:2], [(fid_cmd, "cMD (K=125)"), (fid_hmc, "HMC (K=61)")]):
        if df is None:
            ax.axis("off"); continue
        data = {mt: [] for mt in ORDER}
        for m in fid_metrics:
            vals = fidelity_vals(df, m)
            for mt in ORDER:
                v = vals.get(mt, np.nan)
                if m == "C2ST_acc":
                    v = abs(v - 0.5)
                data[mt].append(v)
        grouped_bars(ax, fid_labels, data, f"Fidelity — {name}  (lower = better)", "metric")

    # sparsity realism: |zero_frac_gen − zero_frac_real|
    ax = axes[0][2]
    groups, data = [], {mt: [] for mt in ORDER}
    for df, name in [(fid_cmd, "cMD"), (fid_hmc, "HMC")]:
        if df is None:
            continue
        groups.append(name)
        zr = df["zero_frac_real"].iloc[0]
        zg = fidelity_vals(df, "zero_frac_gen")
        for mt in ORDER:
            data[mt].append(abs(zg.get(mt, np.nan) - zr))
    grouped_bars(ax, groups, data, "Sparsity realism  |zero-frac gen − real|  (lower=better)",
                 "zero-fraction error")

    # ── row 2: UTILITY (Δ vs no-aug) ───────────────────────────────────────────
    # within-study AUPRC
    ax = axes[1][0]
    groups, data = [], {mt: [] for mt in ORDER}
    for df, name in [(dn_ibd, "IBD"), (dn_crc, "CRC")]:
        if df is None:
            continue
        groups.append(name)
        d = delta_over_clf(df, "mean")
        for mt in ORDER:
            data[mt].append(d.get(mt, np.nan))
    grouped_bars(ax, groups, data, "Within-study  ΔAUPRC vs no-aug", "ΔAUPRC", baseline0=True)

    # cross-study AUPRC
    ax = axes[1][1]
    groups, data = [], {mt: [] for mt in ORDER}
    for d in ["crc", "adenoma", "ibd"]:
        if cs[d] is None:
            continue
        groups.append(d.upper())
        dd = delta_over_clf(cs[d], "auprc_mean")
        for mt in ORDER:
            data[mt].append(dd.get(mt, np.nan))
    grouped_bars(ax, groups, data, "Cross-study (LODO)  ΔAUPRC vs no-aug", "ΔAUPRC", baseline0=True)

    # cross-study AUROC
    ax = axes[1][2]
    groups, data = [], {mt: [] for mt in ORDER}
    for d in ["crc", "adenoma", "ibd"]:
        if cs[d] is None:
            continue
        groups.append(d.upper())
        dd = delta_over_clf(cs[d], "auroc_mean")
        for mt in ORDER:
            data[mt].append(dd.get(mt, np.nan))
    grouped_bars(ax, groups, data, "Cross-study (LODO)  ΔAUROC vs no-aug", "ΔAUROC", baseline0=True)

    fig.legend(handles=[Patch(color=COL[mt], label=NICE[mt]) for mt in ORDER],
               loc="upper center", ncol=3, fontsize=11, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Tree vs non-tree microbiome generators — fidelity (row 1) and "
                 "augmentation utility (row 2), TaxaPLN-aligned", y=1.035, fontsize=14)
    fig.tight_layout()
    out = ROOT / args.out
    stamp_fig(fig); fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"[summary] wrote {out}")


if __name__ == "__main__":
    main()

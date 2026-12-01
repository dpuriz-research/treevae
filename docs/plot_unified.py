"""Figures for the UNIFIED comparison set — built entirely from scored
metrics.json / metrics_per_batch.csv under outputs/gold/<cohort>/<cohort>_uni_*.

Three figures, each answering one question the deck asks:
  fig_unified_scoreboard.png   likelihood x inference style, both metrics
  fig_arch_axis.png            the u->z conditioner axis (VAE row only)
  fig_diversity_calibration.png generated vs real alpha/beta diversity, per batch

Everything is read from disk; no model reload, no training.
"""
import json, glob, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "deck_assets"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, RULE = "#1A1A1A", "#5A5A5A", "#2B5C8A", "#D8D8D8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "font.size": 11,
})

H2_MAX = 0.29289322
FAM = ["dtm", "dm", "ltn", "ln"]
FAM_LABEL = {"dtm": "DTM", "dm": "DM", "ltn": "LTN", "ln": "LN"}
FAM_COLOR = {"DTM": "#5B9BD5", "DM": "#2B5C8A", "LTN": "#E0A264", "LN": "#C0724A"}
ROW = ["vae", "paper", "gibbs"]
ROW_LABEL = {"vae": "Pure VAE", "paper": "Paper-mix", "gibbs": "Gibbs"}
COHORTS = ["combined4", "healthy_nonnewborn", "disease_nonnewborn", "hmc_qc"]
METRICS = [("rdr_hellinger2_equal_batch", r"$h^2$"), ("mmd2_equal_batch", r"MMD$^2$")]


def load_unified():
    """One row per scored unified cell, with its axis coordinates parsed out."""
    recs = []
    for f in glob.glob(str(ROOT / "outputs/gold/*/*_uni_*/metrics.json")):
        m = json.loads(Path(f).read_text())
        if m.get("gen_mode") != "prior":
            continue
        d = Path(f).parent
        coh = Path(f).parts[-3]
        tag = d.name[len(coh) + 5:]          # strip "<cohort>_uni_"
        parts = tag.split("_")
        rec = dict(cohort=coh, row=parts[0], lik=parts[1], arm="_".join(parts[2:]),
                   run=d.name, run_dir=str(d))
        for k, _ in METRICS:
            rec[k] = m.get(k)
        recs.append(rec)
    return pd.DataFrame(recs)


def _cell(df, coh, row, lik, arm):
    h = df[(df.cohort == coh) & (df.row == row) & (df.lik == lik) & (df.arm == arm)]
    return None if h.empty else h.iloc[0]


# ── 1. scoreboard: likelihood x inference, both metrics, all cohorts ─────────
def fig_scoreboard(df, path):
    cohorts = [c for c in COHORTS if (df.cohort == c).any()]
    if not cohorts:
        print("  scoreboard: no data"); return
    fig, axes = plt.subplots(len(METRICS), len(cohorts),
                             figsize=(3.7 * len(cohorts), 4.3 * len(METRICS)),
                             squeeze=False)
    for r, (key, mlab) in enumerate(METRICS):
        for c, coh in enumerate(cohorts):
            ax = axes[r][c]
            x = np.arange(len(FAM)); w = 0.26
            any_bar = False
            for i, row in enumerate(ROW):
                vals = []
                for lik in FAM:
                    cell = _cell(df, coh, row, lik, "ref")   # gate-free reference
                    vals.append(cell[key] if cell is not None and pd.notna(cell[key]) else np.nan)
                if np.all(np.isnan(vals)):
                    continue
                any_bar = True
                ax.bar(x + (i - 1) * w, vals, w, label=ROW_LABEL[row],
                       color=ACCENT, alpha=[1.0, 0.6, 0.32][i],
                       edgecolor="white", linewidth=0.5)
            ax.set_xticks(x); ax.set_xticklabels([FAM_LABEL[f] for f in FAM], fontsize=10)
            if any_bar:
                ax.set_yscale("log")
            if key.startswith("rdr_"):
                ax.axhline(H2_MAX, color=MUTED, lw=0.8, ls=":")
            ax.set_title(f"{coh}\n{mlab}" if r == 0 else mlab,
                         fontsize=11.5, fontweight="bold", loc="left")
            if c == 0:
                ax.set_ylabel(f"{mlab}  (equal-batch, log)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=RULE, lw=0.6, alpha=0.6); ax.set_axisbelow(True)
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Likelihood × inference style  (gate-free reference cells)",
                 fontsize=14, fontweight="bold", y=1.005)
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {path.name}")


# ── 2. architecture axis (VAE row only) ─────────────────────────────────────
ARCH = ["film", "linear", "mlp", "attention", "ref", "mhattn"]
ARCH_LABEL = {"film": "film", "linear": "linear", "mlp": "mlp",
              "attention": "attention", "ref": "xattn1\n(ref)", "mhattn": "mhattn"}


def fig_arch(df, path):
    sub = df[(df.row == "vae") & (df.arm.isin(ARCH))]
    cohorts = [c for c in COHORTS if (sub.cohort == c).any()]
    if not cohorts:
        print("  arch: no data"); return
    fig, axes = plt.subplots(len(METRICS), len(cohorts),
                             figsize=(4.3 * len(cohorts), 4.0 * len(METRICS)),
                             squeeze=False)
    for r, (key, mlab) in enumerate(METRICS):
        for c, coh in enumerate(cohorts):
            ax = axes[r][c]
            for lik in FAM:
                ys, xs = [], []
                for i, a in enumerate(ARCH):
                    cell = _cell(sub, coh, "vae", lik, a)
                    if cell is not None and pd.notna(cell[key]):
                        xs.append(i); ys.append(cell[key])
                if ys:
                    ax.plot(xs, ys, "o-", color=FAM_COLOR[FAM_LABEL[lik]],
                            label=FAM_LABEL[lik], lw=1.8, ms=6)
            ax.set_xticks(range(len(ARCH)))
            ax.set_xticklabels([ARCH_LABEL[a] for a in ARCH], fontsize=8.5, rotation=30, ha="right")
            if ax.lines:
                ax.set_yscale("log")
            ax.set_title(f"{coh}\n{mlab}" if r == 0 else mlab,
                         fontsize=11.5, fontweight="bold", loc="left")
            if c == 0:
                ax.set_ylabel(f"{mlab} (log)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=RULE, lw=0.6, alpha=0.6); ax.set_axisbelow(True)
    h, l = axes[0][0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False,
                   fontsize=10, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("The u→z conditioner axis  (all cells within 6.6% on parameter count)",
                 fontsize=13.5, fontweight="bold", y=1.075)
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {path.name}")


# ── 3. diversity calibration from the per-batch CSVs ────────────────────────
DIV = [("richness", "Richness (taxa detected)"),
       ("shannon", "Shannon"),
       ("eff_rank", "Effective rank (CLR PCA)")]


def fig_diversity(df, path, cohort="hmc_qc"):
    """generated vs real, one point per BATCH, for the best cell of each family."""
    sub = df[(df.cohort == cohort) & (df.arm == "ref")]
    if sub.empty:
        print(f"  diversity: no scored ref cells on {cohort}"); return
    # pick, per family, the scored cell with the lowest h2
    picks = []
    for lik in FAM:
        s = sub[(sub.lik == lik)].dropna(subset=["rdr_hellinger2_equal_batch"])
        if s.empty:
            continue
        picks.append(s.sort_values("rdr_hellinger2_equal_batch").iloc[0])
    if not picks:
        print("  diversity: nothing to plot"); return

    fig, axes = plt.subplots(1, len(DIV), figsize=(5.0 * len(DIV), 4.5), squeeze=False)
    for k, (col, lab) in enumerate(DIV):
        ax = axes[0][k]
        lo, hi = np.inf, -np.inf
        for rec in picks:
            pb = Path(rec["run_dir"]) / "metrics_per_batch.csv"
            if not pb.exists():
                continue
            d = pd.read_csv(pb)
            rc, gc = f"real_{col}", f"gen_{col}"
            if rc not in d.columns or gc not in d.columns:
                continue
            d = d.dropna(subset=[rc, gc])
            if d.empty:
                continue
            ax.scatter(d[rc], d[gc], s=26, alpha=0.75,
                       color=FAM_COLOR[FAM_LABEL[rec["lik"]]],
                       label=f"{FAM_LABEL[rec['lik']]} · {ROW_LABEL[rec['row']]}",
                       edgecolor="white", linewidth=0.4)
            lo = min(lo, d[rc].min(), d[gc].min()); hi = max(hi, d[rc].max(), d[gc].max())
        if np.isfinite(lo):
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.1, ls="--", zorder=0)
            ax.text(hi, hi, " perfect", fontsize=8.5, color=MUTED, va="center")
        ax.set_xlabel(f"real {lab}"); ax.set_ylabel(f"generated {lab}")
        ax.set_title(lab, fontsize=12, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=RULE, lw=0.6, alpha=0.5); ax.set_axisbelow(True)
    h, l = axes[0][0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="upper center", ncol=min(4, len(l)), frameon=False,
                   fontsize=10, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(f"Generated vs real diversity, one point per batch — {cohort}",
                 fontsize=13.5, fontweight="bold", y=1.13)
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  wrote {path.name}")


if __name__ == "__main__":
    df = load_unified()
    print(f"scored unified cells: {len(df)}")
    if len(df):
        print(df.groupby(["cohort", "row"]).size().to_string())
    fig_scoreboard(df, OUT / "fig_unified_scoreboard.png")
    fig_arch(df, OUT / "fig_arch_axis.png")
    fig_diversity(df, OUT / "fig_diversity_gen_vs_real.png", cohort="hmc_qc")
    print("done")

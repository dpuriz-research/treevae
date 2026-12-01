"""Dashboard-style EDA + the batch-vs-phenotype signal evidence.

  fig_signal_recovery.png   how strongly batch vs disease reads out, before and
                            after correction -- the central claim of the project
  fig_cohort_dashboard.png  four-panel cohort overview: study sizes, disease mix
                            by study, geography, sequencing platform
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "deck_assets"
OUT.mkdir(exist_ok=True)

INK, MUTED, RULE = "#1A1A1A", "#5A5A5A", "#D8D8D8"
BATCH_C, DIS_C = "#2B5C8A", "#C0724A"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "font.size": 11,
})


def fig_signal_recovery():
    """How strongly study identity vs host phenotype reads out, in three spaces.

    Each cohort gets a phenotype that ACTUALLY VARIES in it: the disease cohort
    is probed on disease, the healthy cohort on BMI (it is healthy by
    construction, so probing disease there would be meaningless).
    """
    csv = OUT / "batch_disease_signal.csv"
    if not csv.exists():
        print("  signal_recovery: no data"); return
    d = pd.read_csv(csv)
    if "cohort" not in d.columns:
        print("  signal_recovery: stale single-cohort CSV; re-run plot_batch_disease_signal.py")
        return
    spaces = ["raw CLR", "u (batch-corrected)", "z (batch-specific)"]
    nice = {"raw CLR": "Real data\n(no model)",
            "u (batch-corrected)": "Corrected\nrepresentation",
            "z (batch-specific)": "Study-aware\nrepresentation"}
    cohorts = [c for c in ("disease_nonnewborn", "healthy_nonnewborn") if (d.cohort == c).any()]
    fig, axes = plt.subplots(1, len(cohorts), figsize=(6.7 * len(cohorts), 5.1), squeeze=False)

    for ci, coh in enumerate(cohorts):
        ax = axes[0][ci]
        g = d[d.cohort == coh]
        pheno = [t for t in g.target.unique() if not t.startswith("batch")][0]
        x = np.arange(len(spaces)); w = 0.36
        for i, (tgt, lab, c) in enumerate([
                ("batch (top 8 studies)", "Which STUDY?", BATCH_C),
                (pheno, f"Which {pheno.split(' (')[0].upper()}?", DIS_C)]):
            vals, errs = [], []
            for sp in spaces:
                r = g[(g.target == tgt) & (g.space == sp)]
                vals.append(float(r.ratio.iloc[0]) if len(r) else np.nan)
                errs.append(float(r["std"].iloc[0] / r.chance.iloc[0]) if len(r) else 0.0)
            ax.bar(x + (i - 0.5) * w, vals, w, yerr=errs, capsize=3, color=c, alpha=0.9,
                   edgecolor="white", linewidth=0.8, label=lab)
            for xi, v in zip(x + (i - 0.5) * w, vals):
                if np.isfinite(v):
                    ax.text(xi, v + 0.16, f"{v:.1f}×", ha="center", fontsize=10.5,
                            fontweight="bold", color=INK)
        ax.axhline(1.0, color=MUTED, lw=1.3, ls="--")
        ax.text(2.5, 1.0, " chance", fontsize=9.5, color=MUTED, va="center")
        ax.set_xticks(x); ax.set_xticklabels([nice[s] for s in spaces], fontsize=10.5)
        if ci == 0:
            ax.set_ylabel("how much better than chance")
        ax.set_ylim(0, 9.4)
        raw_b = float(g[(g.target == "batch (top 8 studies)") & (g.space == "raw CLR")].ratio.iloc[0])
        raw_p = float(g[(g.target == pheno) & (g.space == "raw CLR")].ratio.iloc[0])
        ax.set_title(f"{coh.replace('_',' ')}\nstudy signal is {raw_b/raw_p:.1f}× the "
                     f"{pheno.split(' (')[0]} signal in the raw data",
                     fontsize=12, fontweight="bold", loc="left")
        ax.legend(frameon=False, fontsize=10.5, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=RULE, lw=0.6, alpha=0.6); ax.set_axisbelow(True)

    fig.suptitle("What microbiome compositions actually encode: which study the sample came from",
                 fontsize=14.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "fig_signal_recovery.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  wrote fig_signal_recovery.png")


def fig_cohort_dashboard():
    """Four-panel cohort overview, dashboard style."""
    pq = OUT / "disease_nonnewborn_meta.parquet"
    if not pq.exists():
        print("  cohort_dashboard: no metadata"); return
    d = pd.read_parquet(pq)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))

    # A. study sizes
    ax = axes[0][0]
    sizes = d.study_name.value_counts().sort_values()
    ax.barh(np.arange(len(sizes)), sizes.values, color=BATCH_C, alpha=0.85,
            edgecolor="white", linewidth=0.4)
    ax.set_yticks([]); ax.set_xlabel("samples in the study")
    ax.set_title(f"A.  {len(sizes)} studies, wildly unequal sizes",
                 fontsize=12.5, fontweight="bold", loc="left")
    ax.text(0.97, 0.06, f"largest {sizes.max():,}  ·  smallest {sizes.min()}\n"
                        f"median {int(sizes.median())}",
            transform=ax.transAxes, ha="right", fontsize=10.5, color=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=0.6, alpha=0.6); ax.set_axisbelow(True)

    # B. disease composition per study -> the confound
    ax = axes[0][1]
    keep = ["healthy", "IBD", "CRC", "T2D"]
    dd = d[d.disease.isin(keep)]
    ct = pd.crosstab(dd.study_name, dd.disease)
    ct = ct.loc[ct.sum(1).sort_values(ascending=False).index[:22]]
    frac = ct.div(ct.sum(1), axis=0)
    bottom = np.zeros(len(frac))
    pal = {"healthy": "#8FBF6F", "IBD": "#C0724A", "CRC": "#8A4B7C", "T2D": "#D9A441"}
    for col in keep:
        if col not in frac.columns:
            continue
        ax.bar(np.arange(len(frac)), frac[col].values, 0.85, bottom=bottom,
               color=pal[col], label=col, edgecolor="white", linewidth=0.3)
        bottom += frac[col].values
    ax.set_xticks([]); ax.set_ylabel("fraction of the study")
    ax.set_ylim(0, 1)
    ax.set_title("B.  Most studies are ONE disease — the confound",
                 fontsize=12.5, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9.5, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, -0.16))
    ax.spines[["top", "right"]].set_visible(False)
    n_pure = int((frac.max(1) > 0.95).sum())
    ax.text(0.02, 0.06, f"{n_pure} of {len(frac)} shown are >95% a single disease",
            transform=ax.transAxes, fontsize=10, color=INK, fontweight="bold")

    # C. geography
    ax = axes[1][0]
    if "country" in d.columns:
        cc = d.country.value_counts().head(12)[::-1]
        ax.barh(np.arange(len(cc)), cc.values, color="#5B9BD5", alpha=0.9,
                edgecolor="white", linewidth=0.4)
        ax.set_yticks(np.arange(len(cc))); ax.set_yticklabels(cc.index, fontsize=9.5)
        ax.set_xlabel("samples")
        ax.set_title(f"C.  {d.country.nunique()} countries — population structure "
                     f"travels with study", fontsize=12.5, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=RULE, lw=0.6, alpha=0.6); ax.set_axisbelow(True)

    # D. technical variable
    ax = axes[1][1]
    tech = next((c for c in ("DNA_extraction_kit", "sequencing_platform")
                 if c in d.columns and d[c].notna().any()), None)
    if tech:
        t = d[tech].fillna("unreported").value_counts().head(10)[::-1]
        ax.barh(np.arange(len(t)), t.values, color="#8A6BB8", alpha=0.9,
                edgecolor="white", linewidth=0.4)
        ax.set_yticks(np.arange(len(t)))
        ax.set_yticklabels([str(x)[:26] for x in t.index], fontsize=9)
        ax.set_xlabel("samples")
        ax.set_title(f"D.  {tech.replace('_',' ')} — a technical driver",
                     fontsize=12.5, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=RULE, lw=0.6, alpha=0.6); ax.set_axisbelow(True)

    fig.suptitle("The cohort at a glance — why study identity carries so much signal",
                 fontsize=14.5, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cohort_dashboard.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  wrote fig_cohort_dashboard.png")


if __name__ == "__main__":
    fig_signal_recovery()
    fig_cohort_dashboard()
    print("done")

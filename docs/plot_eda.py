"""Cohort / filtering EDA plots for disease_nonnewborn (cMD) and hmc_qc (HMC),
from the cached bundle metadata parquets."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "deck_assets"

INK = "#1A1A1A"; MUTED = "#5A5A5A"; ACCENT = "#2B5C8A"; RULE = "#D8D8D8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12,
})

DISEASE_ORDER = ["healthy", "IBD", "CRC", "T2D", "other"]
DISEASE_COLOR = {"healthy": "#2B5C8A", "IBD": "#C0724A", "CRC": "#E0A264", "T2D": "#8AA9C8", "other": "#BBBBBB"}


def primary_disease(s):
    if s == "healthy":
        return "healthy"
    for d in ("IBD", "CRC", "T2D"):
        if d in s:
            return d
    return "other"


def fig_funnel(stages, out_path, title):
    labels, vals = zip(*stages)
    fig, ax = plt.subplots(figsize=(9.5, 0.62 * len(labels) + 0.9))
    y = np.arange(len(labels))[::-1]
    max_v = max(vals)
    for i, (yi, v) in enumerate(zip(y, vals)):
        ax.barh([yi], [v], color=ACCENT, height=0.52, alpha=1.0 - 0.12 * i)
    for yi, v, lab in zip(y, vals, labels):
        ax.text(v + max_v * 0.015, yi, f"{v:,}", va="center", fontsize=10.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5)
    ax.set_xlim(0, max_v * 1.16)
    ax.set_xlabel("samples")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_batch_size_dist(sizes_a, sizes_b, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    # Counts come FROM the data -- they were hardcoded, and silently kept saying
    # "64 studies" after the cohort was re-filtered to 47.
    for ax, sizes, lab, n in [(axes[0], sizes_a, f"disease_nonnewborn — {len(sizes_a)} studies", None),
                               (axes[1], sizes_b, f"hmc_qc — {len(sizes_b)} projects", None)]:
        bins = np.logspace(np.log10(max(sizes.min(), 1)), np.log10(sizes.max()), 22)
        ax.hist(sizes, bins=bins, color=ACCENT, alpha=0.85, edgecolor="white", linewidth=0.4)
        ax.set_xscale("log")
        ax.axvline(sizes.median(), color=INK, linestyle="--", linewidth=1.1)
        ax.text(sizes.median() * 1.15, ax.get_ylim()[1] * 0.9 if ax.get_ylim()[1] else 1,
                f"median {int(sizes.median())}", fontsize=9.5, color=MUTED)
        ax.set_xlabel("samples per batch (log scale)")
        ax.set_ylabel("# batches")
        ax.set_title(lab, fontsize=12.5, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("Batch-size imbalance is severe in both cohorts", fontsize=14.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_disease_batch_confound(meta, out_path, top_n=24):
    meta = meta.copy()
    meta["primary_disease"] = meta["disease"].map(primary_disease)
    sizes = meta.groupby("study_name").size().sort_values(ascending=False)
    top_studies = sizes.head(top_n).index.tolist()
    ct = pd.crosstab(meta[meta["study_name"].isin(top_studies)]["study_name"],
                      meta[meta["study_name"].isin(top_studies)]["primary_disease"])
    ct = ct.reindex(index=top_studies, columns=[d for d in DISEASE_ORDER if d in ct.columns], fill_value=0)
    frac = ct.div(ct.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(10, 0.34 * top_n + 1.4))
    left = np.zeros(len(frac))
    y = np.arange(len(frac))[::-1]
    for d in frac.columns:
        ax.barh(y, frac[d].values, left=left, color=DISEASE_COLOR.get(d, "#999999"),
                label=d, height=0.68)
        left += frac[d].values
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s}  (n={ct.loc[s].sum()})" for s in frac.index], fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of samples by primary disease label")
    ax.legend(frameon=False, fontsize=10, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.set_title(f"Disease is confounded with study — top {top_n} studies by size", fontsize=13.5, fontweight="bold", loc="left", pad=28)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_region_instrument(meta, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    reg = meta["region"].value_counts()
    reg = reg[reg.index != "unknown"]
    ax = axes[0]
    ax.barh(range(len(reg)), reg.values[::-1], color=ACCENT, alpha=0.85, height=0.62)
    ax.set_yticks(range(len(reg)))
    ax.set_yticklabels(reg.index[::-1], fontsize=10)
    ax.set_xlabel("samples")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    ax.set_title("Geographic region", fontsize=12.5, fontweight="bold", loc="left")

    instr = meta["instrument"].value_counts().head(8)
    ax2 = axes[1]
    ax2.barh(range(len(instr)), instr.values[::-1], color="#C0724A", alpha=0.85, height=0.62)
    ax2.set_yticks(range(len(instr)))
    ax2.set_yticklabels(instr.index[::-1], fontsize=10)
    ax2.set_xlabel("samples")
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.tick_params(left=False)
    ax2.set_title("Sequencing instrument", fontsize=12.5, fontweight="bold", loc="left")

    fig.suptitle("hmc_qc — technical heterogeneity absorbed into the batch covariate",
                 fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_qc_yield(out_path):
    """Bar of what each HMC QC stage removes, using the exact printed funnel deltas."""
    stages = [
        ("stool, single-site\n(390 projects)", 145955),
        ("− mixed/non-in-vivo\nsite labels", 127328),
        ("− thin studies\n(<100/project, pre-QC)", 119019),
        ("− low depth or\nlow richness", 102446),
        ("− thin studies\n(re-cut post-QC)", 101737),
    ]
    labels, vals = zip(*stages)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(labels))
    for i, (xi, v) in enumerate(zip(x, vals)):
        ax.bar([xi], [v], color=ACCENT, width=0.55, alpha=1.0 - 0.14 * i)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 2500, f"{v:,}", ha="center", fontsize=10.5, color=INK)
    for i in range(1, len(vals)):
        drop = vals[i - 1] - vals[i]
        ax.annotate(f"−{drop:,}", xy=(i - 0.5, (vals[i-1]+vals[i]) / 2), fontsize=9,
                    color=MUTED, ha="center", style="italic")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, max(vals) * 1.14)
    ax.set_ylabel("samples remaining")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title("hmc_qc: QC funnel (measured on this load)", fontsize=14, fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    dis_meta = pd.read_parquet(OUT / "disease_nonnewborn_meta.parquet")
    hmc_meta = pd.read_parquet(OUT / "hmc_qc_meta.parquet")

    fig_funnel([("stool samples", 21026), ("+ age/disease/batch-presence\nfilters", 14624),
                ("+ prevalence-taxa filter\n(drop zero-detection)", 14443)],
               OUT / "fig_funnel_disease.png", "disease_nonnewborn: cohort funnel")

    fig_qc_yield(OUT / "fig_funnel_hmc.png")

    dis_sizes = dis_meta.groupby("study_name").size()
    hmc_sizes = hmc_meta.groupby("project").size()
    fig_batch_size_dist(dis_sizes, hmc_sizes, OUT / "fig_batch_sizes.png")

    fig_disease_batch_confound(dis_meta, OUT / "fig_disease_confound.png")
    fig_region_instrument(hmc_meta, OUT / "fig_hmc_region_instrument.png")

    print("done")
    print("disease_nonnewborn batches:", len(dis_sizes), "min/median/max:", dis_sizes.min(), dis_sizes.median(), dis_sizes.max())
    print("hmc_qc batches:", len(hmc_sizes), "min/median/max:", hmc_sizes.min(), hmc_sizes.median(), hmc_sizes.max())

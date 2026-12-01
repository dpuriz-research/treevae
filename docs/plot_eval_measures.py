"""Eval-measure / design-choice plots for the slide deck, built from the
already-scored metrics.json files under outputs/gold/{disease_nonnewborn,hmc_qc}.
No model reload needed -- everything here reads existing metrics.
"""
import json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "deck_assets"

INK = "#1A1A1A"
MUTED = "#5A5A5A"
ACCENT = "#2B5C8A"
RULE = "#D8D8D8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12,
})

FAM_COLORS = {"DM": "#2B5C8A", "DTM": "#5B9BD5", "LN": "#C0724A", "LTN": "#E0A264"}
STYLE_ORDER = ["vae", "gibbs", "paper"]
STYLE_LABEL = {"vae": "Pure VAE", "gibbs": "Gibbs", "paper": "Paper-mix"}
FAM_ORDER = ["dm", "dtm", "ln", "ltn"]
FAM_LABEL = {"dm": "DM", "dtm": "DTM", "ln": "LN", "ltn": "LTN"}

#: THE TWO FIDELITY METRICS, always shown together.
#:
#: Every figure that reports h^2 also reports MMD^2, because they fail
#: differently and a claim resting on one alone is not safe. h^2 is a squared
#: Hellinger between real and the 50/50 real+generated mixture -- BOUNDED on
#: [0, 0.29289], so it saturates: once the supports are disjoint it pins at the
#: max and stops distinguishing "slightly wrong" from "hopeless". MMD^2 is an
#: unbounded kernel two-sample statistic with no ceiling, so it keeps resolving
#: exactly where h^2 has flattened. Both are computed EQUAL-PER-BATCH (the
#: `_equal_batch` variants), so neither is dominated by whichever batch happens
#: to carry the most samples, and the two are read on the same cells.
#:
#: Where they disagree, that disagreement is the finding -- do not pick one.
METRICS = [
    ("rdr_hellinger2_equal_batch", r"$h^2$", "squared Hellinger, bounded at 0.293"),
    ("mmd2_equal_batch",           r"MMD$^2$", "kernel two-sample, unbounded"),
]
H2_MAX = 0.29289322


def load_metrics(cohort):
    rows = []
    for d in sorted(glob.glob(str(ROOT / f"outputs/gold/{cohort}/*"))):
        mp = Path(d) / "metrics.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        if m.get("gen_mode") != "prior":
            continue
        rows.append(m)
    return pd.DataFrame(rows)


def zoo_cell(df, cohort, style, fam, gate):
    name = f"{cohort}_zoo_{style}_{fam}_{gate}"
    hit = df[df["run_name"] == name]
    if hit.empty:
        return None
    return hit.iloc[0]


def fig_design_choice_h2(dfs, out_path):
    """Grouped bars by likelihood family x inference style, gate-free.

    Rows = metric (h^2, MMD^2), columns = cohort. Same cells in every panel, so
    a family that wins on one metric and loses on the other is visible as a
    change in bar ORDER between the two rows rather than hidden by figure choice.
    """
    cohorts = [("disease_nonnewborn", "disease_nonnewborn (cMD)"),
               ("hmc_qc", "hmc_qc (HMC 16S)")]
    fig, axes = plt.subplots(len(METRICS), len(cohorts),
                             figsize=(12, 4.4 * len(METRICS)), squeeze=False)
    for r, (key, mlabel, mnote) in enumerate(METRICS):
        for c, (cohort, label) in enumerate(cohorts):
            ax = axes[r][c]
            df = dfs[cohort]
            x = np.arange(len(FAM_ORDER))
            width = 0.26
            for i, style in enumerate(STYLE_ORDER):
                vals = []
                for fam in FAM_ORDER:
                    row = zoo_cell(df, cohort, style, fam, "nogate")
                    vals.append(row[key] if row is not None and key in row else np.nan)
                ax.bar(x + (i - 1) * width, vals, width, label=STYLE_LABEL[style],
                       color=ACCENT, alpha=[1.0, 0.62, 0.32][i], edgecolor="white", linewidth=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels([FAM_LABEL[f] for f in FAM_ORDER])
            ax.set_yscale("log")
            # the saturation ceiling exists only for h^2; MMD^2 is unbounded
            if key.startswith("rdr_hellinger2"):
                ax.axhline(H2_MAX, color=MUTED, linewidth=0.8, linestyle=":")
                ax.text(3.35, H2_MAX, "max (disjoint)", fontsize=8.5, color=MUTED,
                        va="center", ha="left")
            ax.set_ylabel(f"{mlabel}  (equal-batch, log)" if c == 0 else "")
            ax.set_title(f"{label}  —  {mlabel}" if r == 0 else f"{mlabel}  ({mnote})",
                         fontsize=12.5, fontweight="bold", loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.6)
            ax.set_axisbelow(True)
    axes[0][0].legend(frameon=False, fontsize=10, loc="upper left")
    fig.suptitle("Fidelity by likelihood family × inference style (gate off)",
                 fontsize=14.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_gate_effect(dfs, out_path):
    """Paired dumbbell: nogate -> batchwide, per family. Rows = metric, cols = cohort.

    The gate is the one design choice where h^2 and MMD^2 most plausibly diverge:
    an independent-Bernoulli mask fixes the marginal richness (which h^2 is
    sensitive to) while injecting isotropic noise into the joint (which MMD^2
    sees and h^2, being a marginal-composition statistic, largely does not). So
    the two rows are the test of whether "the gate helps" is metric-dependent.
    """
    cohorts = [("disease_nonnewborn", "disease_nonnewborn"), ("hmc_qc", "hmc_qc")]
    fig, axes = plt.subplots(len(METRICS), len(cohorts),
                             figsize=(12, 4.4 * len(METRICS)), squeeze=False)
    for r, (key, mlabel, mnote) in enumerate(METRICS):
        for c, (cohort, label) in enumerate(cohorts):
            ax = axes[r][c]
            df = dfs[cohort]
            yi = 0
            yticks, yticklabels = [], []
            for style in STYLE_ORDER:
                for fam in FAM_ORDER:
                    r0 = zoo_cell(df, cohort, style, fam, "nogate")
                    r1 = zoo_cell(df, cohort, style, fam, "batchwide")
                    if r0 is None or r1 is None or key not in r0 or key not in r1:
                        yi += 1
                        continue
                    v0, v1 = r0[key], r1[key]
                    color = FAM_COLORS[FAM_LABEL[fam]]
                    ax.plot([v0, v1], [yi, yi], color=RULE, linewidth=1.6, zorder=1)
                    ax.scatter([v0], [yi], color=color, s=34, zorder=2)
                    ax.scatter([v1], [yi], color=color, s=34, zorder=2, marker="D",
                               edgecolor="white", linewidth=0.4)
                    yticklabels.append(f"{FAM_LABEL[fam]} · {STYLE_LABEL[style]}")
                    yticks.append(yi)
                    yi += 1
            ax.set_yticks(yticks)
            ax.set_yticklabels(yticklabels, fontsize=9.5)
            ax.set_xscale("log")
            ax.set_xlabel(f"{mlabel} (equal-batch, log scale)")
            ax.set_title(f"{label}  —  {mlabel}" if r == 0 else f"{mlabel}  ({mnote})",
                         fontsize=12.5, fontweight="bold", loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="x", color=RULE, linewidth=0.6, alpha=0.6)
            ax.invert_yaxis()
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=MUTED, markersize=7, label="gate off"),
               Line2D([0], [0], marker="D", color="w", markerfacecolor=MUTED, markersize=6, label="gate on (batch-wide)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Does the zero-inflation gate help?", fontsize=14.5, fontweight="bold", y=1.08)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_alpha_beta_ratio(dfs, out_path):
    """Bar: richness ratio (alpha) and eff-rank ratio (beta) gen/real, nogate cells, both cohorts."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex="col")
    metrics = [("richness_ratio_mean", "Richness ratio (gen / real)", "alpha diversity"),
               ("eff_rank_ratio_mean", "Effective-rank ratio (gen / real)", "beta diversity / dispersion")]
    for col, cohort in enumerate(["disease_nonnewborn", "hmc_qc"]):
        df = dfs[cohort]
        x = np.arange(len(FAM_ORDER))
        width = 0.26
        for row_i, (key, ylab, sub) in enumerate(metrics):
            ax = axes[row_i, col]
            for i, style in enumerate(STYLE_ORDER):
                vals = []
                for fam in FAM_ORDER:
                    r = zoo_cell(df, cohort, style, fam, "nogate")
                    vals.append(r[key] if r is not None and pd.notna(r[key]) else np.nan)
                ax.bar(x + (i - 1) * width, vals, width, label=STYLE_LABEL[style],
                       color=ACCENT, alpha=[1.0, 0.62, 0.32][i], edgecolor="white", linewidth=0.5)
            ax.axhline(1.0, color=INK, linewidth=1.0, linestyle="--", zorder=0)
            ax.set_xticks(x); ax.set_xticklabels([FAM_LABEL[f] for f in FAM_ORDER])
            if col == 0:
                ax.set_ylabel(ylab, fontsize=10.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.6)
            ax.set_axisbelow(True)
            if row_i == 0:
                ax.set_title({"disease_nonnewborn": "disease_nonnewborn", "hmc_qc": "hmc_qc"}[cohort],
                             fontsize=13, fontweight="bold", loc="left")
    axes[0, 0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("Alpha / beta diversity fidelity — generated vs. real (1.0 = exact match)",
                 fontsize=14.5, fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


#: per-batch CSV column names for the same two metrics (metrics_per_batch.csv
#: uses bare names, not the `_equal_batch` aggregate keys)
PER_BATCH_METRICS = [("hellinger2", r"per-batch $h^2$"), ("mmd2", r"per-batch MMD$^2$")]


def fig_per_batch_spread(cohort, run_names, out_path, title):
    """Box/strip of the per-batch metric spread for a few runs in one cohort.

    One panel per metric. The SPREAD is the point of this figure rather than the
    centre -- a run can carry a respectable aggregate while individual batches
    sit near the ceiling -- so both metrics are shown: h^2 saturates per batch
    exactly as it does in aggregate, and MMD^2 is what still separates two runs
    whose per-batch h^2 have both pinned.
    """
    palette = [ACCENT, "#5B9BD5", "#C0724A", "#E0A264"]
    fig, axes = plt.subplots(1, len(PER_BATCH_METRICS),
                             figsize=(9.5 * len(PER_BATCH_METRICS), 4.6), squeeze=False)
    for mi, (col, ylab) in enumerate(PER_BATCH_METRICS):
        ax = axes[0][mi]
        data, labels, colors = [], [], []
        for i, (run, lab) in enumerate(run_names):
            p = ROOT / f"outputs/gold/{cohort}/{run}/metrics_per_batch.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            if col not in d.columns:
                continue
            data.append(d[col].dropna().values)
            labels.append(lab)
            colors.append(palette[i % len(palette)])
        if not data:
            continue
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.55,
                        medianprops=dict(color=INK, linewidth=1.4))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.35); patch.set_edgecolor(c)
        for i, d in enumerate(data):
            jitter = (np.random.default_rng(0).random(len(d)) - 0.5) * 0.25
            ax.scatter(np.full(len(d), i + 1) + jitter, d, s=9, color=colors[i],
                       alpha=0.55, zorder=3)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=10.5)
        ax.set_ylabel(ylab)
        if col == "hellinger2":
            ax.axhline(H2_MAX, color=MUTED, linewidth=0.8, linestyle=":")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title if mi == 0 else ylab, fontsize=13.5, fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_h2_scale(out_path):
    fig, ax = plt.subplots(figsize=(9.5, 1.7))
    grad = np.linspace(0, 0.29289, 400).reshape(1, -1)
    ax.imshow(grad, aspect="auto", cmap="Blues", extent=[0, 0.29289, 0, 1])
    ax.set_yticks([])
    ax.set_xlim(0, 0.29289)
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.29289])
    ax.set_xticklabels(["0.000\nidentical", "0.05", "0.10", "0.15", "0.20", "0.25", "0.293\ndisjoint"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(r"$h^2$ scale (squared Hellinger, real vs. 50/50 real+generated mixture)", fontsize=12.5, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    dfs = {c: load_metrics(c) for c in ["disease_nonnewborn", "hmc_qc"]}
    for c, df in dfs.items():
        print(c, len(df), "prior-scored runs")

    fig_design_choice_h2(dfs, OUT / "fig_design_choice_h2.png")
    fig_gate_effect(dfs, OUT / "fig_gate_effect.png")
    fig_alpha_beta_ratio(dfs, OUT / "fig_alpha_beta_ratio.png")
    fig_h2_scale(OUT / "fig_h2_scale.png")

    fig_per_batch_spread("disease_nonnewborn",
        [("disease_nonnewborn_zoo_vae_dtm_nogate", "DTM · VAE"),
         ("disease_nonnewborn_zoo_gibbs_dtm_nogate", "DTM · Gibbs"),
         ("disease_nonnewborn_zoo_vae_ltn_nogate", "LTN · VAE"),
         ("disease_nonnewborn_zoo_gibbs_ltn_nogate", "LTN · Gibbs")],
        OUT / "fig_perbatch_disease.png", "disease_nonnewborn — per-batch fidelity spread")

    fig_per_batch_spread("hmc_qc",
        [("hmc_qc_zoo_vae_dtm_nogate", "DTM · VAE"),
         ("hmc_qc_zoo_gibbs_dtm_nogate", "DTM · Gibbs"),
         ("hmc_qc_zoo_vae_ltn_nogate", "LTN · VAE"),
         ("hmc_qc_zoo_gibbs_ltn_nogate", "LTN · Gibbs")],
        OUT / "fig_perbatch_hmcqc.png", "hmc_qc — per-batch fidelity spread")

    print("done")

"""Per-batch alpha/beta diversity CALIBRATION plots -- real vs. generated,
one point per batch, rather than a single gen/real ratio. Reads
metrics_per_batch.csv directly (no rerun needed). More informative than
plot_eval_measures.fig_alpha_beta_ratio: shows distribution shape and
whether small/large batches are modeled differently.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "deck_assets"

INK = "#1A1A1A"; MUTED = "#5A5A5A"; ACCENT = "#2B5C8A"; RULE = "#D8D8D8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12,
})

MODEL_COLORS = {
    "DTM · VAE": "#2B5C8A",
    "LTN · VAE": "#C0724A",
}
METRICS = [
    ("richness", "real_richness", "gen_richness", "Richness (alpha)"),
    ("shannon", "real_shannon", "gen_shannon", "Shannon index (alpha)"),
    ("simpson", "real_simpson", "gen_simpson", "Simpson index (alpha)"),
    ("eff_rank", "real_eff_rank", "gen_eff_rank", "Effective rank, CLR-PCA (beta)"),
]


def fig_calibration(cohort, runs, out_path, title):
    """runs: dict[label -> run_name]"""
    dfs = {}
    for label, run in runs.items():
        p = ROOT / f"outputs/gold/{cohort}/{run}/metrics_per_batch.csv"
        dfs[label] = pd.read_csv(p)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5))
    for ax, (key, rcol, gcol, title_m) in zip(axes.flat, METRICS):
        all_vals = []
        for label, d in dfs.items():
            x, y = d[rcol].values, d[gcol].values
            n = d["n_real_total"].values if "n_real_total" in d else np.full(len(x), 40)
            size = 14 + 40 * (n / max(n.max(), 1))
            ax.scatter(x, y, s=size, color=MODEL_COLORS[label], alpha=0.55,
                       edgecolor="white", linewidth=0.4, label=label)
            all_vals.extend(x.tolist()); all_vals.extend(y.tolist())
        lo, hi = min(all_vals), max(all_vals)
        pad = (hi - lo) * 0.06
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK, linewidth=1.0,
                linestyle="--", zorder=0)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("real"); ax.set_ylabel("generated")
        ax.set_title(title_m, fontsize=12.5, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=RULE, linewidth=0.5, alpha=0.6)
        ax.set_axisbelow(True)
        ax.set_aspect("equal", adjustable="box")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=11, bbox_to_anchor=(0.5, 1.02), markerscale=1.6)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.06)
    fig.text(0.5, -0.01, "each point = one batch; point size ~ batch N; dashed line = perfect calibration",
              ha="center", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_calibration(
        "disease_nonnewborn",
        {"DTM · VAE": "disease_nonnewborn_zoo_vae_dtm_nogate",
         "LTN · VAE": "disease_nonnewborn_zoo_vae_ltn_nogate"},
        OUT / "fig_calibration_disease.png",
        "disease_nonnewborn — diversity calibration, per batch",
    )
    fig_calibration(
        "hmc_qc",
        {"DTM · VAE": "hmc_qc_zoo_vae_dtm_nogate",
         "LTN · VAE": "hmc_qc_zoo_vae_ltn_nogate"},
        OUT / "fig_calibration_hmcqc.png",
        "hmc_qc — diversity calibration, per batch",
    )
    print("done")

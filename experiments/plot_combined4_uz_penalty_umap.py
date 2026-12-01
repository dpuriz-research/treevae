#!/usr/bin/env python
"""Plot u/z UMAPs for the matched combined4 DTM and LTN penalty ablation.

This is a read-only analysis of existing checkpoints' ``z_latents.parquet``
files.  It does not train or re-score a model.  ``elbo`` has no active u->z
residual penalty; ``elbo_mrvi`` adds the fixed-scale MrVI-style penalty
``lambda_z * [-log N(z-u; 0, I)]`` with lambda_z=1 in these runs.

The figure uses posterior means for every held model/data row, colors points by
study, and reports native-space study silhouette (after feature standardizing)
and the mean residual norm.  Each panel's UMAP is fit independently, so the
diagnostics and color mixing--not absolute UMAP axes--are the comparison.

Usage:
    /Users/dpuriz/Applications/miniconda3/envs/genai/bin/python \
      experiments/plot_combined4_uz_penalty_umap.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import umap
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import load_bundle  # noqa: E402


RUNS = {
    "DTM": {
        "ELBO (no $u\\to z$ penalty)": "combined4_dtm_iid_elbo",
        "MrVI penalty ($\\lambda_z=1$)": "combined4_dtm_iid_elbo_mrvi",
    },
    "LTN": {
        "ELBO (no $u\\to z$ penalty)": "combined4_ltn_iid_elbo",
        "MrVI penalty ($\\lambda_z=1$)": "combined4_ltn_iid_elbo_mrvi",
    },
}
OUT = ROOT / "docs" / "deck_assets" / "fig_combined4_uz_penalty_umap.png"
CSV_OUT = ROOT / "docs" / "deck_assets" / "fig_combined4_uz_penalty_umap_summary.csv"
PALETTE = ["#2c7fb8", "#f28e2b", "#2ca25f", "#bc5090"]


def study_metadata(run_dir: Path) -> np.ndarray:
    """Return the study labels in the same deterministic order as latents."""
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu",
                      weights_only=False)
    bundle = load_bundle(ckpt["config"], ROOT)
    metadata = bundle["metadata"].reset_index(drop=True)
    return metadata["study_name"].astype(str).to_numpy()


def diagnostics(u: np.ndarray, z: np.ndarray, study: np.ndarray) -> tuple[float, float]:
    """Native-space, feature-scale-invariant study separation and residual size."""
    silhouette = silhouette_score(StandardScaler().fit_transform(u), study)
    residual = float(np.linalg.norm(z - u, axis=1).mean())
    return float(silhouette), residual


def embed(latent: np.ndarray, seed: int) -> np.ndarray:
    """A deterministic, per-panel UMAP for visualizing cluster mixing."""
    x = StandardScaler().fit_transform(latent)
    return umap.UMAP(n_neighbors=30, min_dist=0.25, metric="euclidean",
                     random_state=seed, n_jobs=1).fit_transform(x)


def main() -> None:
    # The four checkpoints use the same combined4 bundle and the latents are
    # written by a sequential DataLoader, so the rows line up with its metadata.
    first_run = ROOT / "outputs" / "gold" / "combined4" / next(iter(RUNS["DTM"].values()))
    study = study_metadata(first_run)
    studies = list(pd.Series(study).value_counts().sort_index().index)
    colors = dict(zip(studies, PALETTE, strict=True))

    panels: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    rows = []
    for family, variants in RUNS.items():
        for variant, run_name in variants.items():
            run_dir = ROOT / "outputs" / "gold" / "combined4" / run_name
            latents = pd.read_parquet(run_dir / "z_latents.parquet")
            u = latents.filter(regex=r"^u\d+$").to_numpy()
            z = latents.filter(regex=r"^z\d+$").to_numpy()
            if len(u) != len(study):
                raise ValueError(f"{run_name}: {len(u)} latent rows but {len(study)} metadata rows")
            u_sil, residual = diagnostics(u, z, study)
            z_sil = float(silhouette_score(StandardScaler().fit_transform(z), study))
            panels[(family, variant)] = (u, z, study)
            rows.append({"family": family, "objective": variant, "space": "u",
                         "study_silhouette": u_sil, "mean_uz_residual": residual})
            rows.append({"family": family, "objective": variant, "space": "z",
                         "study_silhouette": z_sil, "mean_uz_residual": residual})

    fig, axes = plt.subplots(2, 4, figsize=(15.6, 7.1), constrained_layout=True)
    family_order = list(RUNS)
    variant_order = list(RUNS["DTM"])
    for row, family in enumerate(family_order):
        for v, variant in enumerate(variant_order):
            u, z, labels = panels[(family, variant)]
            residual = np.linalg.norm(z - u, axis=1).mean()
            for space_offset, (space, latent) in enumerate((("u", u), ("z", z))):
                ax = axes[row, 2 * v + space_offset]
                xy = embed(latent, seed=100 * row + 10 * v + space_offset)
                for name in studies:
                    keep = labels == name
                    ax.scatter(xy[keep, 0], xy[keep, 1], s=7, alpha=0.58,
                               color=colors[name], linewidths=0, label=name)
                sil = silhouette_score(StandardScaler().fit_transform(latent), labels)
                ax.set_title(f"{space}: study sil. {sil:.2f}", fontsize=9.5, pad=4)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("#c9cdd2")
            axes[row, 2 * v].set_ylabel(
                f"{family}\\nmean $\\|z-u\\|$ = {residual:.2f}", fontsize=10,
                fontweight="bold")

    for v, variant in enumerate(variant_order):
        axes[0, 2 * v].annotate(variant, xy=(0.5, 1.28), xycoords="axes fraction",
                                 ha="center", va="bottom", fontsize=11,
                                 fontweight="bold", color="#285B86")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, title="study", loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.045), frameon=False, fontsize=8.5,
               title_fontsize=8.5, markerscale=1.6)
    fig.suptitle("combined4 posterior means: u / z organization across the residual penalty",
                 fontsize=14, fontweight="bold", y=1.03)
    fig.text(0.5, -0.005,
             "Points are colored by study. Lower study silhouette indicates better mixing; "
             "each UMAP is fit independently, so compare color separation rather than axes.",
             ha="center", fontsize=9)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(CSV_OUT, index=False)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"wrote {OUT}")
    print(f"wrote {CSV_OUT}")


if __name__ == "__main__":
    main()

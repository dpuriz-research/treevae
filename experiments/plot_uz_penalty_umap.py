#!/usr/bin/env python
"""Deck figure ``fig_uz_penalty_umap``: u/z UMAPs across the MrVI penalty.

Four combined4 cells -- {DTM, LTN} x {plain ELBO, ELBO + MrVI penalty} -- shown
as u (batch-corrected) against z (study-specific), coloured by study.  The
slide's question is whether the MrVI residual penalty changes what dominates
each latent, so the comparison that matters runs DOWN each family's two rows.

Two deliberate choices, both fixing defects in the figure this replaces:

1. **Matched arms.**  The previous figure's LTN cells were ``uz_type=xattn1``
   with the zero-inflation gate ON while its DTM cells were ``mhattn``
   (``n_ctx=4``) with the gate off, so the LTN/DTM contrast confounded the
   likelihood with the conditioner and the gate.  Every cell here is
   ``mhattn``/``n_ctx=4`` and gate-free; only the likelihood and the objective
   differ.

2. **Re-encoded from ``best_model.pt``.**  A run's ``z_latents.parquet`` tracks
   the FINAL optimizer state, which is not the early-stopped best checkpoint
   (measured MAE up to ~0.5 per latent coordinate on these cohorts).  Rows are
   re-encoded here under the current source tree instead.

The LTN configs stay silent on ``psi_explicit_effects``, so ``model="tree"``
takes the post-2026-08-23 drawn-MVN psi default.  The figure this replaces was
built from July checkpoints trained under the old point-decoder default, where
LTN's z separation reads ~0.03 instead of ~0.15.

Usage:
    /Users/dpuriz/Applications/miniconda3/envs/genai/bin/python \
      experiments/plot_uz_penalty_umap.py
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
from treevae.loader import build_model  # noqa: E402

RUN_ROOT = ROOT / "outputs" / "gold" / "combined4"
#: (row label, run directory).  Row order is the slide's order.
ROWS = (
    ("DTM\nplain ELBO", "combined4_deckuz_dtm"),
    ("DTM\nELBO + MrVI", "combined4_deckuz_dtm_mrvi"),
    ("LTN\nplain ELBO", "combined4_deckuz_ltn"),
    ("LTN\nELBO + MrVI", "combined4_deckuz_ltn_mrvi"),
)
OUT = ROOT / "docs" / "deck_assets" / "fig_uz_penalty_umap.png"
CSV_OUT = ROOT / "docs" / "deck_assets" / "fig_uz_penalty_umap_summary.csv"

#: Study display names and colours, matching the figure this replaces.
DISPLAY = {
    "HMP_2019_ibdmdb": "HMP IBDMDB (2019)",
    "JieZ_2017": "Jie (2017)",
    "VatanenT_2016": "Vatanen (2016)",
    "YachidaS_2019": "Yachida (2019)",
}
COLORS = {
    "HMP_2019_ibdmdb": "#2b7bba",
    "JieZ_2017": "#f28e2b",
    "VatanenT_2016": "#2ca25f",
    "YachidaS_2019": "#d6414a",
}
SEED = 42


def encode(run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Posterior-mean u and its batch-shifted z, from the BEST checkpoint."""
    checkpoint = torch.load(run_dir / "best_model.pt", map_location="cpu",
                            weights_only=False)
    bundle = load_bundle(checkpoint["config"], ROOT)
    model = build_model(checkpoint, bundle, device="cpu")
    model.eval()

    u_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []
    loader = torch.utils.data.DataLoader(bundle["dataset"], batch_size=256)
    with torch.no_grad():
        for counts, _props, batch, _phenotype, _subject in loader:
            h = model._enc_hidden(counts, batch)
            u = model.enc_mu(h)
            z = model._apply_uz(u, batch, h=h, posterior=True)
            u_parts.append(u.cpu().numpy())
            z_parts.append(z.cpu().numpy())
    study = bundle["metadata"].reset_index(drop=True)["study_name"].astype(str).to_numpy()
    return np.concatenate(u_parts), np.concatenate(z_parts), study, checkpoint["config"]


def embed(latent: np.ndarray, seed: int) -> np.ndarray:
    """One deterministic UMAP per panel; axes are descriptive only."""
    return umap.UMAP(n_neighbors=30, min_dist=0.25, metric="euclidean",
                     random_state=seed, n_jobs=1).fit_transform(
                         StandardScaler().fit_transform(latent))


def main() -> None:
    panels = {}
    reference_study = None
    rows = []
    for label, run_name in ROWS:
        u, z, study, config = encode(RUN_ROOT / run_name)
        if reference_study is None:
            reference_study = study
        elif not np.array_equal(study, reference_study):
            raise ValueError(f"{run_name}: study labels differ from the first run")
        if config["uz_type"] != "mhattn" or config.get("zero_inflated"):
            raise ValueError(
                f"{run_name}: expected the matched arm (mhattn, gate off), got "
                f"uz_type={config['uz_type']!r} zero_inflated={config.get('zero_inflated')!r}")
        panels[label] = (u, z, study)
        residual = float(np.linalg.norm(z - u, axis=1).mean())
        for space, latent in (("u", u), ("z", z)):
            rows.append({
                "row": label.replace("\n", " "), "run": run_name, "space": space,
                "model": config["model"], "loss_mode": config["loss_mode"],
                "study_silhouette": float(silhouette_score(latent, study)),
                "study_silhouette_standardized":
                    float(silhouette_score(StandardScaler().fit_transform(latent), study)),
                "mean_uz_residual": residual,
            })

    studies = sorted(DISPLAY, key=lambda s: list(DISPLAY).index(s))
    fig, axes = plt.subplots(len(ROWS), 2, figsize=(7.4, 14.2))
    fig.subplots_adjust(left=0.20, right=0.985, top=0.955, bottom=0.062,
                        hspace=0.06, wspace=0.04)

    for r, (label, _run) in enumerate(ROWS):
        u, z, study = panels[label]
        for c, (space, latent) in enumerate((("u", u), ("z", z))):
            ax = axes[r, c]
            xy = embed(latent, seed=SEED + 10 * r + c)
            for name in studies:
                keep = study == name
                ax.scatter(xy[keep, 0], xy[keep, 1], s=7, alpha=0.62,
                           color=COLORS[name], linewidths=0, label=DISPLAY[name])
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#c8cdd3")
            sil = silhouette_score(latent, study)
            ax.set_title(f"study sil. {sil:.2f}", fontsize=8.5, pad=2.5, color="#444444")
        axes[r, 0].set_ylabel(label, fontsize=11, fontweight="bold", labelpad=12)

    axes[0, 0].annotate("$u$ (batch-corrected latent)", xy=(0.5, 1.075),
                        xycoords="axes fraction", ha="center", fontsize=12)
    axes[0, 1].annotate("$z$ (study-specific latent)", xy=(0.5, 1.075),
                        xycoords="axes fraction", ha="center", fontsize=12)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, title="Study", loc="lower center", ncol=4,
               frameon=False, fontsize=9, title_fontsize=10, markerscale=1.9,
               bbox_to_anchor=(0.5, 0.004))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(CSV_OUT, index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nwrote {OUT}")
    print(f"wrote {CSV_OUT}")


if __name__ == "__main__":
    main()

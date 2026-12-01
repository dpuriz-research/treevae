#!/usr/bin/env python
"""Recreate the historical combined4 u/z notebook comparison from checkpoints.

No model is trained here.  The script explicitly re-encodes the observed rows
with the *best* checkpoint under the active source tree, rather than relying on
the run's ``z_latents.parquet`` convenience table.  It compares the short,
five-taxon notebook pair with a current, all-taxa, gate-free matched pair.

Outputs:
  docs/deck_assets/fig_combined4_latent_replay_umap.png
  docs/deck_assets/fig_combined4_latent_replay_summary.png
  docs/deck_assets/fig_combined4_latent_replay_metrics.csv
  docs/deck_assets/fig_archived_healthy12plus_latent_forensic.png
  docs/deck_assets/fig_archived_healthy12plus_latent_forensic_metrics.csv

The UMAP panels intentionally reproduce the notebook convention: LTN and DTM
are jointly embedded separately for u and z within each run set.  UMAP axes are
descriptive.  The summary panels use native latent coordinates and quantify
study-associated variation, study silhouette, and the u->z residual.

The separate ``archived_healthy12plus`` panel is deliberately *not* treated as
an LTN-versus-DTM experiment.  It reproduces the remembered dot display from
the old Healthy-12+ notebook runs with current code and best checkpoints, then
labels the configuration mismatch that prevents a likelihood conclusion.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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


@dataclass(frozen=True)
class RunSet:
    label: str
    note: str
    ltn: Path
    dtm: Path


RUN_SETS = (
    RunSet(
        label="Historical notebook replay",
        note="5 taxa · depth 500 · 1,000 training rows · 30 epochs",
        ltn=ROOT / "outputs/playground/combined4_tree_ltn_baseline",
        dtm=ROOT / "outputs/playground/combined4_dtm_baseline",
    ),
    RunSet(
        label="Current all-taxa replay",
        note="149 taxa · depth 100,000 · matched 1,000-row training arm · up to 300 epochs",
        ltn=ROOT / "outputs/gold/combined4/combined4_n1000g_ltn_mhattn_iid_elbo",
        dtm=ROOT / "outputs/gold/combined4/combined4_n1000g_dtm_mhattn_iid_elbo",
    ),
)

OUT_DIR = ROOT / "docs" / "deck_assets"
UMAP_OUT = OUT_DIR / "fig_combined4_latent_replay_umap.png"
SUMMARY_OUT = OUT_DIR / "fig_combined4_latent_replay_summary.png"
METRICS_OUT = OUT_DIR / "fig_combined4_latent_replay_metrics.csv"
ARCHIVED_OUT = OUT_DIR / "fig_archived_healthy12plus_latent_forensic.png"
ARCHIVED_METRICS_OUT = OUT_DIR / "fig_archived_healthy12plus_latent_forensic_metrics.csv"
MAX_PER_STUDY = 250
ARCHIVED_MAX_PER_STUDY = 75
SEED = 42
COLORS = {
    "HMP_2019_ibdmdb": "#bc5090",
    "JieZ_2017": "#f28e2b",
    "VatanenT_2016": "#2ca25f",
    "YachidaS_2019": "#2c7fb8",
}

ARCHIVED_LTN = ROOT / "outputs/playground/healthy_age12plus_cmd_allbatches_tree_ltn_all_batches"
ARCHIVED_DTM = ROOT / "outputs/playground/healthy_age12plus_cmd_allbatches_dtm_all_batches"


def _latent_columns(frame: pd.DataFrame, prefix: str) -> np.ndarray:
    cols = [f"{prefix}{i}" for i in range(sum(c.startswith(prefix) for c in frame.columns))]
    return frame.loc[:, cols].to_numpy(dtype=np.float32)


def encode_checkpoint(run_dir: Path, checkpoint_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Posterior-mean u/z under a selected checkpoint and current source code."""
    checkpoint = torch.load(run_dir / checkpoint_name, map_location="cpu", weights_only=False)
    bundle = load_bundle(checkpoint["config"], ROOT)
    model = build_model(checkpoint, bundle, device="cpu")
    model.eval()

    u_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []
    loader = torch.utils.data.DataLoader(bundle["dataset"], batch_size=256)
    with torch.no_grad():
        for counts, _props, batch, _phenotype, _subject in loader:
            # Use posterior=True so an optional amortized batch random effect is
            # represented by q(r|x,u,b)'s mean, matching reconstruction.
            h = model._enc_hidden(counts, batch)
            u = model.enc_mu(h)
            z = model._apply_uz(u, batch, h=h, posterior=True)
            u_parts.append(u.cpu().numpy())
            z_parts.append(z.cpu().numpy())
    study = bundle["metadata"].reset_index(drop=True)["study_name"].astype(str).to_numpy()
    return np.concatenate(u_parts), np.concatenate(z_parts), study, bundle


def pair_data(run_set: RunSet) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict]]:
    result = {
        "LTN": encode_checkpoint(run_set.ltn, "best_model.pt"),
        "DTM": encode_checkpoint(run_set.dtm, "best_model.pt"),
    }
    ltn_u, _ltn_z, ltn_study, ltn_bundle = result["LTN"]
    dtm_u, _dtm_z, dtm_study, dtm_bundle = result["DTM"]
    if not (np.array_equal(ltn_study, dtm_study)
            and np.array_equal(ltn_bundle["taxa"], dtm_bundle["taxa"])
            and torch.equal(ltn_bundle["dataset"].counts, dtm_bundle["dataset"].counts)):
        raise ValueError(f"{run_set.label}: LTN and DTM do not share identical observed rows/taxa")
    return result


def stratified_indices(study: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    selected = []
    for name in sorted(np.unique(study)):
        rows = np.flatnonzero(study == name)
        selected.append(rng.choice(rows, size=min(MAX_PER_STUDY, len(rows)), replace=False))
    return np.sort(np.concatenate(selected))


def joint_umap(groups: list[np.ndarray]) -> list[np.ndarray]:
    """Notebook-style joint fit; dimensions are deliberately left unrotated."""
    counts = [len(x) for x in groups]
    joined = np.vstack(groups)
    coords = umap.UMAP(n_neighbors=30, min_dist=0.25, metric="euclidean",
                       random_state=SEED, n_jobs=1, init="spectral").fit_transform(joined)
    return list(np.split(coords, np.cumsum(counts)[:-1]))


def study_geometry(x: np.ndarray, study: np.ndarray) -> tuple[float, float]:
    """Fraction of standardized latent variance explained by study and silhouette."""
    x = StandardScaler().fit_transform(x)
    mean = x.mean(axis=0, keepdims=True)
    total = float(np.square(x - mean).sum())
    between = 0.0
    for name in np.unique(study):
        part = x[study == name]
        between += len(part) * float(np.square(part.mean(axis=0, keepdims=True) - mean).sum())
    silhouette = float(silhouette_score(x, study))
    return between / total, silhouette


def native_geometry(x: np.ndarray, study: np.ndarray) -> dict[str, float]:
    """Unstandardized geometry used to diagnose real centroid collapse.

    The within-share answers a direct question in the original latent: after
    subtracting each study centroid, how much of the total variation remains?
    A small value is a genuine near-centroid collapse, unlike a narrow-looking
    UMAP panel whose scale is arbitrary.
    """
    center = x.mean(axis=0, keepdims=True)
    total_ss = float(np.square(x - center).sum())
    within_ss = 0.0
    for name in np.unique(study):
        group = x[study == name]
        within_ss += float(np.square(group - group.mean(axis=0, keepdims=True)).sum())
    covariance = np.cov(x, rowvar=False)
    eig = np.clip(np.linalg.eigvalsh(np.atleast_2d(covariance)), 0.0, None)
    weight = eig / eig.sum() if eig.sum() > 0 else eig
    effective_rank = float(np.exp(-np.sum(weight[weight > 0] * np.log(weight[weight > 0]))))
    return {
        "total_ss": total_ss,
        "within_ss": within_ss,
        "within_share": within_ss / total_ss if total_ss else float("nan"),
        "effective_rank": effective_rank,
    }


def state_audit(run_dir: Path, best_u: np.ndarray, best_z: np.ndarray) -> dict[str, float]:
    """Check whether the saved convenience table follows final or best state."""
    stored = pd.read_parquet(run_dir / "z_latents.parquet")
    stored_u, stored_z = _latent_columns(stored, "u"), _latent_columns(stored, "z")
    final_u, final_z, _study, _bundle = encode_checkpoint(run_dir, "model.pt")
    if stored_u.shape != best_u.shape:
        raise ValueError(f"{run_dir}: stored latent shape differs from checkpoint output")
    return {
        "stored_to_best_u_mae": float(np.abs(stored_u - best_u).mean()),
        "stored_to_best_z_mae": float(np.abs(stored_z - best_z).mean()),
        "stored_to_final_u_mae": float(np.abs(stored_u - final_u).mean()),
        "stored_to_final_z_mae": float(np.abs(stored_z - final_z).mean()),
    }


def plot_umaps(all_data: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict]]]) -> None:
    # This figure is used inside a Beamer slide, so the row descriptions must
    # remain horizontal and the plots need to survive down-scaling.  The slide
    # title supplies the conclusion; the figure just shows the matched replay.
    fig, axes = plt.subplots(len(RUN_SETS), 4, figsize=(15.2, 6.25))
    fig.subplots_adjust(left=0.070, right=0.99, top=0.88, bottom=0.12,
                        hspace=0.42, wspace=0.025)
    if len(RUN_SETS) == 1:
        axes = axes[None, :]

    for row, run_set in enumerate(RUN_SETS):
        data = all_data[run_set.label]
        idx = stratified_indices(data["LTN"][2])
        ltn_u, ltn_z, study, _ = data["LTN"]
        dtm_u, dtm_z, _study2, _ = data["DTM"]
        u_coords = joint_umap([ltn_u[idx], dtm_u[idx]])
        z_coords = joint_umap([ltn_z[idx], dtm_z[idx]])
        panels = (("LTN", "u", u_coords[0], ltn_u, ltn_z),
                  ("LTN", "z", z_coords[0], ltn_u, ltn_z),
                  ("DTM", "u", u_coords[1], dtm_u, dtm_z),
                  ("DTM", "z", z_coords[1], dtm_u, dtm_z))
        for col, (model, space, xy, u, z) in enumerate(panels):
            ax = axes[row, col]
            for name in sorted(np.unique(study)):
                keep = study[idx] == name
                ax.scatter(xy[keep, 0], xy[keep, 1], s=8, alpha=0.62,
                           color=COLORS.get(name, "#555555"), linewidths=0)
            variance, silhouette = study_geometry(u if space == "u" else z, study)
            ax.set_title(f"{model} {space}\nstudy var. {variance:.0%}; sil. {silhouette:.2f}",
                         fontsize=8.7, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#c8cdd3")
        short_label = "Historic\nmatched" if row == 0 else "Current\nmatched"
        axes[row, 0].set_ylabel(short_label, fontsize=9.0, fontweight="bold", labelpad=8)

    handles = [Line2D([], [], marker="o", linestyle="", color=COLORS[name], label=name,
                      markersize=6) for name in sorted(COLORS)]
    fig.legend(handles=handles, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=7.6)
    fig.text(0.5, 0.055,
             "Within each row, LTN and DTM share a UMAP fit for u and another for z. "
             "Use study-color separation and the native-space statistics—not axes—for comparison.",
             ha="center", fontsize=7.7)
    fig.savefig(UMAP_OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_summary(metrics: pd.DataFrame) -> None:
    # Restrict this summary to z: u is study-mixed for both models and is shown
    # in the UMAP figure.  The three native-space quantities below make the
    # visual claim testable without relying on UMAP scale or shape.
    z = metrics.loc[metrics["space"] == "z"].copy()
    z["pair"] = z["run_set"].map({
        "Historical notebook replay": "Historical\nmatched pair",
        "Current all-taxa replay": "Current\nmatched pair",
    })
    pair_order = ["Historical\nmatched pair", "Current\nmatched pair"]
    model_order = ["LTN", "DTM"]
    colors = {"LTN": "#285B86", "DTM": "#E68A00"}
    x = np.arange(len(pair_order))
    width = 0.32

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.7), constrained_layout=True)
    values = (
        ("Within-study z variation", "native total variation remaining (%)",
         "native_within_share", 100.0),
        ("Study separation in z", "standardized study silhouette", "study_silhouette", 1.0),
        ("Size of the u→z shift", r"mean $\Vert z-u\Vert$", "mean_uz_norm", 1.0),
    )
    for ax, (title, ylabel, field, scale) in zip(axes, values):
        for j, model in enumerate(model_order):
            vals = [float(z.loc[(z["pair"] == pair) & (z["model"] == model), field].iloc[0]) * scale
                    for pair in pair_order]
            ax.bar(x + (j - 0.5) * width, vals, width=width, color=colors[model], label=model)
            for xi, value in zip(x + (j - 0.5) * width, vals):
                ax.text(xi, value, f"{value:.0f}" if scale == 100.0 else f"{value:.2f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set(title=title, ylabel=ylabel, xticks=x, xticklabels=pair_order)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Matched checkpoint replay: latent geometry supports the UMAP pattern",
                 fontsize=13, fontweight="bold")
    fig.savefig(SUMMARY_OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)


def archived_indices(study: np.ndarray) -> np.ndarray:
    """Small, study-balanced display sample for the 32-study archived plot."""
    rng = np.random.default_rng(SEED)
    selected = []
    for name in sorted(np.unique(study)):
        rows = np.flatnonzero(study == name)
        selected.append(rng.choice(rows, size=min(ARCHIVED_MAX_PER_STUDY, len(rows)), replace=False))
    return np.sort(np.concatenate(selected))


def plot_archived_forensic() -> pd.DataFrame:
    """Recreate the remembered Healthy-12+ display without treating it as matched."""
    ltn_u, ltn_z, ltn_study, ltn_bundle = encode_checkpoint(ARCHIVED_LTN, "best_model.pt")
    dtm_u, dtm_z, dtm_study, dtm_bundle = encode_checkpoint(ARCHIVED_DTM, "best_model.pt")
    # The archived runs differ slightly in retained rows.  Do not make them a
    # joint UMAP or claim a controlled model contrast; each panel is a visual
    # replay of the run that produced the remembered phenomenon.
    studies = sorted(set(ltn_study) | set(dtm_study))
    cmap = plt.get_cmap("tab20", len(studies))
    colors = {study: cmap(i) for i, study in enumerate(studies)}
    panels = (
        ("LTN", "u", ltn_u, ltn_study, ltn_bundle),
        ("LTN", "z", ltn_z, ltn_study, ltn_bundle),
        ("DTM", "u", dtm_u, dtm_study, dtm_bundle),
        ("DTM", "z", dtm_z, dtm_study, dtm_bundle),
    )
    rows: list[dict[str, object]] = []
    fig, axes = plt.subplots(1, 4, figsize=(15.4, 3.7))
    fig.subplots_adjust(left=0.035, right=0.995, top=0.72, bottom=0.19, wspace=0.03)
    for ax, (model, space, latent, study, bundle) in zip(axes, panels):
        idx = archived_indices(study)
        xy = umap.UMAP(n_neighbors=30, min_dist=0.25, metric="euclidean",
                       random_state=SEED, n_jobs=1, init="spectral").fit_transform(latent[idx])
        for name in studies:
            keep = study[idx] == name
            if keep.any():
                ax.scatter(xy[keep, 0], xy[keep, 1], s=5.5, alpha=0.68,
                           color=colors[name], linewidths=0)
        native = native_geometry(latent, study)
        standardized_variance, silhouette = study_geometry(latent, study)
        ax.set_title(f"{model} {space}\nwithin-study {native['within_share']:.1%}; "
                     f"sil. {silhouette:.2f}", fontsize=9.2, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#c8cdd3")
        rows.append({
            "model": model,
            "space": space,
            "n_rows": len(latent),
            "n_taxa": bundle["K"],
            "n_studies": len(np.unique(study)),
            "within_study_share": native["within_share"],
            "total_ss": native["total_ss"],
            "within_ss": native["within_ss"],
            "effective_rank": native["effective_rank"],
            "standardized_study_variance_fraction": standardized_variance,
            "study_silhouette": silhouette,
            "mean_uz_norm": float(np.linalg.norm((ltn_z - ltn_u) if model == "LTN" else (dtm_z - dtm_u), axis=1).mean()),
            "mean_uz_sqnorm": float(np.square((ltn_z - ltn_u) if model == "LTN" else (dtm_z - dtm_u)).sum(axis=1).mean()),
        })
    fig.suptitle("Archived Healthy-12+ latent replay (best checkpoints; diagnostic only)",
                 fontsize=13.5, fontweight="bold", y=0.995)
    fig.text(0.5, 0.10,
             "32 study colors; every panel has its own UMAP fit. The LTN z dots persist under current code, "
             "but this archive is not matched: LTN K=16 / 30 epochs / conditional ψ; DTM K=10 / 300 epochs.",
             ha="center", fontsize=8.4)
    fig.savefig(ARCHIVED_OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)
    archived_metrics = pd.DataFrame(rows)
    archived_metrics.to_csv(ARCHIVED_METRICS_OUT, index=False)
    return archived_metrics


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_data: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict]]] = {}
    rows: list[dict[str, object]] = []
    for run_set in RUN_SETS:
        data = pair_data(run_set)
        all_data[run_set.label] = data
        for model_name, run_dir in (("LTN", run_set.ltn), ("DTM", run_set.dtm)):
            u, z, study, bundle = data[model_name]
            audit = state_audit(run_dir, u, z)
            for space, latent in (("u", u), ("z", z)):
                variance, silhouette = study_geometry(latent, study)
                native = native_geometry(latent, study)
                rows.append({
                    "run_set": run_set.label,
                    "run_note": run_set.note,
                    "model": model_name,
                    "space": space,
                    "n_rows": len(latent),
                    "n_taxa": bundle["K"],
                    "study_variance_fraction": variance,
                    "study_silhouette": silhouette,
                    "native_within_share": native["within_share"],
                    "native_effective_rank": native["effective_rank"],
                    "mean_uz_norm": float(np.linalg.norm(z - u, axis=1).mean()),
                    "rms_uz": float(np.sqrt(np.mean(np.square(z - u)))),
                    **audit,
                })
    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_OUT, index=False)
    plot_umaps(all_data)
    plot_summary(metrics)
    archived_metrics = plot_archived_forensic()
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nArchived Healthy-12+ diagnostic:")
    print(archived_metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"wrote {UMAP_OUT}")
    print(f"wrote {SUMMARY_OUT}")
    print(f"wrote {METRICS_OUT}")
    print(f"wrote {ARCHIVED_OUT}")
    print(f"wrote {ARCHIVED_METRICS_OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
latent_uz_plot.py — visualise the u and z latent spaces for REAL vs GENERATED
samples, coloured by study batch.

Latents in this model (random_effect mode):
  u  = encoder posterior latent.  The encoder is BATCH-FREE, so u is the
       "debatched" representation — by construction it carries no batch signal.
  z  = uz(u, disease_label) = u + MrVI-style disease (u->z) effect.  Still no
       batch (batch enters only at decode via the random effect r_b).

So colouring u / z by batch is a debatching diagnostic: well-mixed colours
(silhouette ~ 0) confirm batch was removed from the latent.  We report the
batch silhouette in each panel title (lower = better mixing).

REAL latents:      u = encode_mu(counts) ; z = uz(u, s_real).
GENERATED latents: per batch, VAMP — seed u = reparam(encode(real seeds)) and
                   z = uz(u, s_seed).  This captures the TRUE generative u, z
                   (not a re-encoding of generated counts).

A single shared PCA(2) is fit on real+generated per space, so the four panels
share coordinates.

Outputs to <run>/latent_uz/:
  latent_uz.png          2x2 grid (rows u/z, cols real/generated), coloured by batch
  latent_uz_silhouette.csv  batch silhouette per (space, source)

Usage:
    python experiments/latent_uz_plot.py --run outputs/treevae/default
    python experiments/latent_uz_plot.py --run outputs/treevae/default \
        --top-batches 12 --cap-per-batch 300
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from treevae import load_bundle                              # noqa: E402
from treevae.loader import build_model                       # noqa: E402
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402

try:
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
except Exception:                                            # pragma: no cover
    PCA = None


def batch_silhouette(X, labels, seed=0, cap=4000):
    """Batch silhouette (lower ~ better mixing). Subsampled for cost."""
    if PCA is None or len(np.unique(labels)) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    if len(X) > cap:
        sel = rng.choice(len(X), cap, replace=False)
        X, labels = X[sel], labels[sel]
    try:
        return float(silhouette_score(X, labels))
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", default=None, help="output dir (default <run>/latent_uz)")
    ap.add_argument("--top-batches", type=int, default=10,
                    help="number of largest study batches to colour")
    ap.add_argument("--cap-per-batch", type=int, default=300,
                    help="max real (and generated) samples per batch")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    log, logfile = setup_logging("latent_uz")
    log_context(log, args=vars(args))
    ckpt = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
    bundle = load_bundle(ckpt["config"], ROOT)
    model = build_model(ckpt, bundle, device="cpu")
    log.info(f"run: {run}  loss_mode: {ckpt['config'].get('loss_mode','elbo')}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    md = bundle["metadata"].reset_index(drop=True).copy()
    counts_t = bundle["dataset"].counts
    # the modelled covariate IS the batch (see src/treevae/model.py); the
    # phenotype codes in bundle["dataset"].s_n are metadata and must NOT be fed
    # to the u->z module (its embedding is sized to the batch levels).
    b_n = bundle["b_n"]
    study = md["study_name"].values
    study_to_b = md.groupby("study_name")["batch_idx"].first().to_dict()

    # pick the largest study batches to colour
    order = pd.Series(study).value_counts()
    batches = order.index[:args.top_batches].tolist()
    print(f"colouring {len(batches)} batches: {batches}")

    u_real, z_real, lab_real = [], [], []
    u_gen, z_gen, lab_gen = [], [], []

    for s in batches:
        idx = np.where(study == s)[0]
        if len(idx) > args.cap_per_batch:
            idx = rng.choice(idx, args.cap_per_batch, replace=False)
        idx = np.sort(idx)
        c = counts_t[idx]; b = b_n[idx]

        with torch.no_grad():
            # real: posterior-mean u (batch-corrected), z = u + uz(u, batch)
            mu, logvar = model.encode(c, b)
            zr = model._apply_uz(mu, b)
            # generated (VAMP): sample u from the same real seeds, same batch
            ug = model.reparam(mu, logvar)
            zg = model._apply_uz(ug, b)

        u_real.append(mu.numpy()); z_real.append(zr.numpy()); lab_real += [s] * len(idx)
        u_gen.append(ug.numpy());  z_gen.append(zg.numpy());  lab_gen += [s] * len(idx)

    u_real = np.concatenate(u_real); z_real = np.concatenate(z_real)
    u_gen = np.concatenate(u_gen);   z_gen = np.concatenate(z_gen)
    lab_real = np.array(lab_real);   lab_gen = np.array(lab_gen)

    if PCA is None:
        print("ERROR: sklearn unavailable — cannot PCA-embed"); return

    # shared PCA per space (fit on real+gen)
    pca_u = PCA(n_components=2, random_state=args.seed).fit(np.vstack([u_real, u_gen]))
    pca_z = PCA(n_components=2, random_state=args.seed).fit(np.vstack([z_real, z_gen]))
    Ur, Ug = pca_u.transform(u_real), pca_u.transform(u_gen)
    Zr, Zg = pca_z.transform(z_real), pca_z.transform(z_gen)

    # silhouettes (on full latent, batch labels)
    sil_rows = [
        dict(space="u", source="real", batch_silhouette=batch_silhouette(u_real, lab_real, args.seed)),
        dict(space="u", source="gen",  batch_silhouette=batch_silhouette(u_gen,  lab_gen,  args.seed)),
        dict(space="z", source="real", batch_silhouette=batch_silhouette(z_real, lab_real, args.seed)),
        dict(space="z", source="gen",  batch_silhouette=batch_silhouette(z_gen,  lab_gen,  args.seed)),
    ]
    sil = pd.DataFrame(sil_rows)

    out = Path(args.out_dir) if args.out_dir else run / "latent_uz"
    out.mkdir(parents=True, exist_ok=True)

    # ── figure: rows u/z, cols real/gen ───────────────────────────────────────
    cmap = plt.get_cmap("tab20")
    colors = {s: cmap(i % 20) for i, s in enumerate(batches)}
    panels = [
        ("u", "real", Ur, lab_real, pca_u), ("u", "gen", Ug, lab_gen, pca_u),
        ("z", "real", Zr, lab_real, pca_z), ("z", "gen", Zg, lab_gen, pca_z),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(14, 11))
    axmap = {("u", "real"): axs[0, 0], ("u", "gen"): axs[0, 1],
             ("z", "real"): axs[1, 0], ("z", "gen"): axs[1, 1]}
    # shared limits per row
    ulim = (np.vstack([Ur, Ug]).min(0), np.vstack([Ur, Ug]).max(0))
    zlim = (np.vstack([Zr, Zg]).min(0), np.vstack([Zr, Zg]).max(0))
    for space, source, E, lab, pca in panels:
        ax = axmap[(space, source)]
        for s in batches:
            m = lab == s
            ax.scatter(E[m, 0], E[m, 1], s=6, alpha=.5, color=colors[s], label=s)
        ev = pca.explained_variance_ratio_ * 100
        ax.set_xlabel(f"PC1 ({ev[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({ev[1]:.0f}%)")
        sval = sil[(sil.space == space) & (sil.source == source)].batch_silhouette.iloc[0]
        ax.set_title(f"{space}-space — {source}  (batch silhouette={sval:.3f})", fontsize=11)
        lim = ulim if space == "u" else zlim
        ax.set_xlim(lim[0][0] - 1, lim[1][0] + 1); ax.set_ylim(lim[0][1] - 1, lim[1][1] + 1)
    handles, labels_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="center right", fontsize=8, markerscale=2,
               title="study batch", framealpha=.9)
    fig.suptitle("u / z latent spaces — real vs generated, coloured by study batch\n"
                 "(encoder is batch-free → low silhouette = batch removed from latent)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 0.86, 0.96])
    stamp_fig(fig); fig.savefig(out / "latent_uz.png", dpi=120); plt.close(fig)

    stamp_df(sil).to_csv(out / "latent_uz_silhouette.csv", index=False)
    print("\n=== batch silhouette (lower = better mixing) ===")
    print(sil.to_string(index=False))
    print(f"\nwrote {out/'latent_uz.png'} and silhouette csv")


if __name__ == "__main__":
    main()

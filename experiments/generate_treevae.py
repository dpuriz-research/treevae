#!/usr/bin/env python
"""
generate_treevae.py — Batch-conditional generation + sanity eval for TreeRatioVAE.

For each requested study/batch, generate synthetic samples (VAMP by default) and
compare them to the real samples of that batch:
  - MMD² (RBF kernel on CLR-transformed compositions)
  - Bray–Curtis: mean within-real, within-gen, and real↔gen dissimilarity
  - PCoA (classical MDS on Bray–Curtis) overlay plot, real vs generated

Usage:
    python experiments/generate_treevae.py --run outputs/treevae/default
    python experiments/generate_treevae.py --run outputs/treevae/default \
        --n-per-batch 200 --top-batches 6 --mode vamp
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import load_bundle, TreeRatioVAE   # noqa: E402
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df   # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402


def clr(p, eps=1e-6):
    p = np.clip(p, eps, None)
    logp = np.log(p)
    return logp - logp.mean(axis=1, keepdims=True)


def rbf_mmd2(X, Y, gamma=None):
    """Unbiased-ish MMD² with median-heuristic bandwidth on CLR features."""
    Z = np.vstack([X, Y])
    if gamma is None:
        d2 = np.sum((Z[:, None] - Z[None]) ** 2, -1)
        med = np.median(d2[d2 > 0])
        gamma = 1.0 / (med + 1e-12)
    def k(A, B):
        d2 = np.sum((A[:, None] - B[None]) ** 2, -1)
        return np.exp(-gamma * d2)
    return float(k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean())


def bray_curtis(A, B):
    """Mean Bray–Curtis dissimilarity between every row of A and every row of B."""
    num = np.abs(A[:, None] - B[None]).sum(-1)
    den = (A[:, None] + B[None]).sum(-1) + 1e-12
    return num / den


def pcoa(dist, k=2):
    """Classical MDS (PCoA) coordinates from a square distance matrix."""
    n = dist.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (dist ** 2) @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]
    return V[:, idx] * np.sqrt(np.clip(w[idx], 0, None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training run dir (has best_model.pt)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-per-batch", type=int, default=200)
    ap.add_argument("--top-batches", type=int, default=6,
                    help="evaluate the N largest study batches")
    ap.add_argument("--mode", choices=["vamp", "prior"], default="vamp")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run     = ROOT / args.run
    out_dir = ROOT / (args.out_dir or (args.run + "/generation"))
    out_dir.mkdir(parents=True, exist_ok=True)
    device  = torch.device(args.device)

    log, logfile = setup_logging("generate_" + Path(args.run.rstrip("/")).name)
    log_context(log, args=vars(args))
    log.info(f"run: {run}  out_dir: {out_dir}  mode: {args.mode}  "
             f"n_per_batch: {args.n_per_batch}  top_batches: {args.top_batches}")

    ckpt = torch.load(run / "best_model.pt", map_location=device, weights_only=False)
    cfg  = ckpt["config"]
    log.info(f"loaded checkpoint: batch_mode={cfg.get('batch_mode','fixed')}  "
             f"model_type={ckpt.get('model_type','tree')}")
    bundle = load_bundle(cfg, ROOT)

    model = TreeRatioVAE(
        n_nodes=bundle["n_nodes"], K=bundle["K"], n_batches=bundle["n_batches"],
        left_mask=bundle["left_mask"], parent_mask=bundle["parent_mask"],
        latent_dim=cfg["latent_dim"], hidden=cfg["hidden"], n_layers=cfg["n_layers"],
        count_depth=cfg["count_depth"],
        batch_mode=cfg.get("batch_mode", "fixed"), re_dim=cfg.get("re_dim", 16),
        n_labels=ckpt.get("n_labels", bundle.get("n_labels", 1)),
        uz_type=ckpt.get("uz_type", cfg.get("uz_type", "film")),
        enc_cond=ckpt.get("enc_cond", cfg.get("enc_cond", "batch")),
        zu_prior_scale=cfg.get("zu_prior_scale", 0.0),
        learn_zu_prior_scale=cfg.get("learn_zu_prior_scale", False),
        kl_z_weight=cfg.get("kl_z_weight", 1.0),
        psi_explicit_effects=cfg.get("psi_explicit_effects", False),
        psi_noise_rank=cfg.get("psi_noise_rank", 8)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    ds      = bundle["dataset"]
    props   = ds.props.numpy()                 # (N, K) real relative abundances
    counts  = ds.counts                         # (N, K) for VAMP encoding
    b_n     = bundle["b_n"]
    s_n     = ds.s_n                            # (N,) labels for label-conditioned encoder

    # pick the largest batches
    uniq, cnt = np.unique(b_n.numpy(), return_counts=True)
    order     = uniq[np.argsort(cnt)[::-1]][: args.top_batches]

    rows = []
    fig, axes = plt.subplots(1, len(order), figsize=(4 * len(order), 4), squeeze=False)
    for ax, bid in zip(axes[0], order):
        mask = (b_n.numpy() == bid)
        real = props[mask]
        n_gen = min(args.n_per_batch, max(real.shape[0], 50))
        gp = model.generate(int(bid), n_gen, mode=args.mode,
                            vamp_counts=counts, vamp_b=b_n, vamp_s=s_n).cpu().numpy()

        Xr, Xg = clr(real), clr(gp)
        mmd = rbf_mmd2(Xr, Xg)
        bc_rg = bray_curtis(real, gp).mean()
        bc_rr = bray_curtis(real, real).mean()
        bc_gg = bray_curtis(gp, gp).mean()
        rows.append(dict(batch=int(bid), n_real=int(mask.sum()), n_gen=n_gen,
                         mmd2_clr=mmd, bc_real_gen=bc_rg,
                         bc_real_real=bc_rr, bc_gen_gen=bc_gg))

        # PCoA overlay (subsample real for speed)
        rsub = real[np.random.default_rng(0).choice(real.shape[0],
                    min(150, real.shape[0]), replace=False)]
        allp = np.vstack([rsub, gp[:150]])
        coords = pcoa(bray_curtis(allp, allp))
        nr = rsub.shape[0]
        ax.scatter(coords[:nr, 0], coords[:nr, 1], s=8, alpha=.5, label="real")
        ax.scatter(coords[nr:, 0], coords[nr:, 1], s=8, alpha=.5, label="gen")
        ax.set_title(f"batch {bid}\nMMD²={mmd:.3f} BC(r,g)={bc_rg:.2f}")
        ax.legend(fontsize=7)

    fig.tight_layout()
    stamp_fig(fig); fig.savefig(out_dir / "pcoa_real_vs_gen.png", dpi=130)
    df = pd.DataFrame(rows)
    stamp_df(df).to_csv(out_dir / "batch_eval.csv", index=False)
    print(df.to_string(index=False))
    print(f"\n[treevae] mean MMD²(CLR)={df.mmd2_clr.mean():.4f}  "
          f"mean BC(real,gen)={df.bc_real_gen.mean():.3f}  "
          f"(real,real)={df.bc_real_real.mean():.3f}")
    print(f"[treevae] wrote {out_dir}/batch_eval.csv and pcoa_real_vs_gen.png")


if __name__ == "__main__":
    main()

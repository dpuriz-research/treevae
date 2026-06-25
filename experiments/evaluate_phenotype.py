#!/usr/bin/env python
"""
evaluate_phenotype.py — Healthy vs non-healthy structure, TaxaPLN-style.

TaxaPLN (arXiv 2507.03588) assesses augmentation by ordinating real vs synthetic
samples (PCoA on Bray–Curtis and Aitchison) coloured by phenotype, checking that
synthetic samples land on the real manifold AND preserve the disease separation.

This script reproduces that view on a labelled cohort (cMD / the TaxaPLN cohort):

  label = healthy (0) vs non-healthy (1, any disease) from sample metadata.
  Real-only PCoA (Bray–Curtis & Aitchison) coloured by phenotype = the reference.
  For each generator, LABEL-AWARE synthetic samples (VAMP-seeded per class, batch-
  matched; MB-GAN from its prior per class's batches) are overlaid on a joint PCoA
  so you can see if augmentation keeps the healthy/disease axis.

Quantitative checks per generator:
  - phenotype silhouette (PCoA-2D) for real vs synthetic (higher ⇒ separation kept)
  - transfer accuracy: a LogReg trained on real CLR labels, applied to synthetic,
    should recover each synthetic sample's seeded label (≈1 ⇒ phenotype preserved).

Usage:
    python experiments/evaluate_phenotype.py \
        --runs outputs/treevae/taxapln,outputs/treevae/taxapln_flat,outputs/treevae/taxapln_mbgan \
        --out-dir outputs/treevae/phenotype_taxapln --cap 250
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import load_bundle, build_model   # noqa: E402
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df   # noqa: E402

try:
    from sklearn.metrics import silhouette_score
    from sklearn.linear_model import LogisticRegression
except Exception:
    silhouette_score = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

NICE = {"tree": "Tree-LTN", "flat": "Flat-Multinom", "mbgan": "MB-GAN",
        "dm_tree": "DM-tree", "dm_flat": "DM-flat"}
LAB_C = {0: "#3b75af", 1: "#d62728"}          # healthy=blue, non-healthy=red
LAB_NAME = {0: "healthy", 1: "non-healthy"}


def clr(counts, eps=1e-6):
    p = counts / counts.sum(1, keepdims=True).clip(1e-9)
    L = np.log(np.clip(p, eps, None)); return L - L.mean(1, keepdims=True)


def bray_curtis(P):
    num = np.abs(P[:, None] - P[None]).sum(-1); den = (P[:, None] + P[None]).sum(-1) + 1e-12
    return num / den


def aitchison(counts, pseudo=0.5):
    P = (counts + pseudo) / (counts + pseudo).sum(1, keepdims=True)
    C = clr(P)
    return np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1))


def pcoa(dist, k=2):
    n = dist.shape[0]; J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (dist ** 2) @ J
    w, V = np.linalg.eigh(B); idx = np.argsort(w)[::-1][:k]
    return V[:, idx] * np.sqrt(np.clip(w[idx], 0, None))


def gen_class(model, pool_c, pool_b, n, depth, rng, device):
    """Label-aware generation: VAMP-seed from a class pool, batch-matched."""
    seeds = rng.integers(0, len(pool_c), n)
    sb = pool_b[seeds].cpu().numpy()
    out = []
    for bid in np.unique(sb):
        nb = int((sb == bid).sum())
        _, gc = model.generate(int(bid), nb, mode="vamp", vamp_counts=pool_c,
                               vamp_b=pool_b, return_counts=True, depth=depth)
        out.append(gc.cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--positive", default=None,
                    help="specific disease for the positive class (token match, e.g. IBD); "
                         "default = all non-healthy")
    ap.add_argument("--negative", default="healthy")
    ap.add_argument("--within-study", action="store_true",
                    help="keep only studies with >= --min-class of BOTH classes "
                         "(removes the study confound)")
    ap.add_argument("--min-class", type=int, default=10)
    ap.add_argument("--cap", type=int, default=250, help="real samples per class")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dirs = [ROOT / r.strip() for r in args.runs.split(",") if r.strip()]
    out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device); rng = np.random.default_rng(args.seed)
    log, logfile = setup_logging("evaluate_phenotype")
    log_context(log, args=vars(args))

    ckpt0 = torch.load(run_dirs[0] / "best_model.pt", map_location=device, weights_only=False)
    bundle = load_bundle(ckpt0["config"], ROOT)
    depth  = ckpt0["config"]["count_depth"]
    counts = bundle["dataset"].counts; b_n = bundle["b_n"]
    labels = bundle["metadata"]["sample_label"].astype(str).values
    study  = bundle["metadata"]["batch_label"].astype(str).values
    pos_name = args.positive or "non-healthy"
    LAB = {0: args.negative, 1: pos_name}

    # binary label: positive = a specific disease (token) or all non-healthy
    if args.positive:
        pos = np.array([args.positive in l.split(";") for l in labels])
        neg = np.array([args.negative in l.split(";") for l in labels])
        keep_mask = pos | neg
        y_full = pos.astype(int)
    else:
        keep_mask = labels != "unknown"                     # drop missing-disease
        y_full = (labels != "healthy").astype(int)

    # within-study: restrict to studies carrying enough of BOTH classes
    if args.within_study:
        good = []
        for s in np.unique(study[keep_mask]):
            m = (study == s) & keep_mask
            if (y_full[m] == 1).sum() >= args.min_class and (y_full[m] == 0).sum() >= args.min_class:
                good.append(s)
        keep_mask = keep_mask & np.isin(study, good)
        print(f"[phenotype] within-study: {len(good)} studies with ≥{args.min_class}/class: {sorted(good)}")

    keep = np.where(keep_mask)[0]
    counts_k = counts[keep]; y_k = y_full[keep]; b_k = b_n[keep]
    if y_k.sum() == 0 or (y_k == 0).sum() == 0:
        raise SystemExit(f"need both {LAB[0]} and {LAB[1]} after filtering")
    print(f"[phenotype] {pos_name} vs {args.negative}: "
          f"{int((y_k==0).sum())} {LAB[0]} / {int(y_k.sum())} {LAB[1]}  (K={bundle['K']})")

    # balanced real subsample per class
    real_idx = []
    for c in (0, 1):
        ic = np.where(y_k == c)[0]
        real_idx.append(rng.choice(ic, min(args.cap, len(ic)), replace=False))
    real_idx = np.concatenate(real_idx)
    real_c = counts_k[real_idx].numpy(); real_y = y_k[real_idx]

    models = {}
    for rd in run_dirs:
        ck = torch.load(rd / "best_model.pt", map_location=device, weights_only=False)
        models[ck.get("model_type", "tree")] = build_model(ck, bundle, device)

    # transfer classifier trained on the kept real CLR
    transfer = None
    if silhouette_score is not None:
        transfer = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
            clr(counts_k.numpy()), y_k)

    panels = [("real", None)] + [(mt, m) for mt, m in models.items()]
    metric_rows = []
    fig, axes = plt.subplots(len(panels), 2, figsize=(11, 4.6 * len(panels)), squeeze=False)
    for r, (name, model) in enumerate(panels):
        if model is None:                                  # real-only reference
            rp = real_c / real_c.sum(1, keepdims=True)
            embs = {"Bray–Curtis": pcoa(bray_curtis(rp)), "Aitchison": pcoa(aitchison(real_c))}
            for ax, (mname, co) in zip(axes[r], embs.items()):
                for c in (0, 1):
                    msk = real_y == c
                    ax.scatter(co[msk, 0], co[msk, 1], s=12, alpha=.6, color=LAB_C[c],
                               label=LAB[c])
                ax.set_title(f"REAL — {mname}", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([]); ax.legend(fontsize=7)
            sil = (silhouette_score(pcoa(bray_curtis(rp)), real_y)
                   if silhouette_score and len(set(real_y)) > 1 else float("nan"))
            metric_rows.append(dict(model="real", phenotype_silhouette=sil,
                                    transfer_acc=float("nan")))
            continue

        # label-aware synthetic, matched count per class
        syn_c, syn_y = [], []
        for c in (0, 1):
            pool = np.where(y_k == c)[0]
            nC = (real_y == c).sum()
            gc = gen_class(model, counts_k[pool].to(device), b_k[pool], nC, depth, rng, device)
            syn_c.append(gc); syn_y.append(np.full(len(gc), c))
        syn_c = np.concatenate(syn_c); syn_y = np.concatenate(syn_y)

        # joint embedding: real + synthetic
        allc = np.vstack([real_c, syn_c]); nr = len(real_c)
        ally = np.concatenate([real_y, syn_y]); is_syn = np.r_[np.zeros(nr), np.ones(len(syn_c))]
        allp = allc / allc.sum(1, keepdims=True)
        embs = {"Bray–Curtis": pcoa(bray_curtis(allp)), "Aitchison": pcoa(aitchison(allc))}
        for ax, (mname, co) in zip(axes[r], embs.items()):
            for c in (0, 1):
                rm = (ally == c) & (is_syn == 0)
                ax.scatter(co[rm, 0], co[rm, 1], s=10, alpha=.25, color=LAB_C[c])
                sm = (ally == c) & (is_syn == 1)
                ax.scatter(co[sm, 0], co[sm, 1], s=14, alpha=.7, marker="x", color=LAB_C[c],
                           label=f"syn {LAB[c]}")
            ax.set_title(f"{NICE.get(name, name)} — {mname}  (real ● faded, syn ✕)", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([]); ax.legend(fontsize=7)

        sil = (silhouette_score(pcoa(bray_curtis(syn_c / syn_c.sum(1, keepdims=True))), syn_y)
               if silhouette_score and len(set(syn_y)) > 1 else float("nan"))
        tacc = float((transfer.predict(clr(syn_c)) == syn_y).mean()) if transfer is not None else float("nan")
        metric_rows.append(dict(model=name, phenotype_silhouette=sil, transfer_acc=tacc))

    scope = "within-study " if args.within_study else ""
    fig.suptitle(f"{pos_name} vs {args.negative} {scope}ordination — real vs synthetic "
                 "(TaxaPLN-style PCoA)", y=1.005, fontsize=14)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "phenotype_pcoa.png", dpi=130, bbox_inches="tight")

    mdf = pd.DataFrame(metric_rows); stamp_df(mdf).to_csv(out / "phenotype_metrics.csv", index=False)
    print("\n=== phenotype preservation ===")
    print("  silhouette: label separation in PCoA-2D (real ref vs synthetic)")
    print("  transfer_acc: real-trained classifier recovers synthetic seeded label (→1 good)")
    print(mdf.round(3).to_string(index=False))
    print(f"\n[phenotype] wrote phenotype_pcoa.png, phenotype_metrics.csv to {out}")


if __name__ == "__main__":
    main()

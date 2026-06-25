#!/usr/bin/env python
"""
evaluate_diversity_multi.py — Per-batch alpha & beta diversity, real vs MANY models.

The multi-model version of evaluate_treevae.py's diversity EDA: for several
generators trained on the SAME cohort (e.g. Tree-LTN, MB-GAN baseline, and
Dirichlet-Multinomial with/without tree), overlay real vs each model's batch-
conditional samples, per study batch.

Outputs to <out-dir>/:
  alpha_by_batch_multi.png  — richness / Shannon / Simpson, grouped bars
                              (median ± IQR) real + each model, per batch
  beta_by_batch_multi.png   — per-batch mean Bray–Curtis: real–real (reference)
                              vs real–gen for each model
  diversity_multi.csv       — the underlying per-batch numbers

Usage:
    python experiments/evaluate_diversity_multi.py \
        --runs outputs/treevae/hmc,outputs/treevae/hmc_mbgan,outputs/treevae/hmc_dmtree,outputs/treevae/hmc_dmflat \
        --out-dir outputs/treevae/diversity_hmc --top-batches 6 --cap 300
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

NICE = {"tree": "Tree-LTN", "flat": "Flat-Multinom", "mbgan": "MB-GAN",
        "dm_tree": "DM-tree", "dm_flat": "DM-flat"}
COL = {"real": "#3b75af", "tree": "#2ca02c", "flat": "#d62728", "mbgan": "#9467bd",
       "dm_tree": "#17becf", "dm_flat": "#ff7f0e"}


def alpha_div(counts):
    c = counts.astype(float); tot = c.sum(1, keepdims=True)
    p = np.divide(c, tot, out=np.zeros_like(c), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.where(p > 0, np.log(p), 0.0)
    return dict(richness=(c > 0).sum(1).astype(float),
                shannon=-(p * lp).sum(1), simpson=1.0 - (p ** 2).sum(1))


def bray_curtis(A, B):
    num = np.abs(A[:, None] - B[None]).sum(-1); den = (A[:, None] + B[None]).sum(-1) + 1e-12
    return num / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated run dirs (same cohort)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--top-batches", type=int, default=6)
    ap.add_argument("--cap", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dirs = [ROOT / r.strip() for r in args.runs.split(",") if r.strip()]
    out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device); rng = np.random.default_rng(args.seed)
    log, logfile = setup_logging("evaluate_diversity_multi")
    log_context(log, args=vars(args))

    ckpt0 = torch.load(run_dirs[0] / "best_model.pt", map_location=device, weights_only=False)
    bundle = load_bundle(ckpt0["config"], ROOT)
    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    md = bundle["metadata"]
    idx2lab = (md.groupby("batch_idx")["batch_label"].first().to_dict()
               if "batch_label" in md.columns else {})
    uniq, cnt = np.unique(b_all.numpy(), return_counts=True)
    batches = list(uniq[np.argsort(cnt)[::-1]][: args.top_batches])
    blabels = [str(idx2lab.get(int(b), f"batch{b}"))[:14] for b in batches]

    models = {}                                            # model_type -> model
    for rd in run_dirs:
        ck = torch.load(rd / "best_model.pt", map_location=device, weights_only=False)
        if ck["K"] != bundle["K"]:
            raise ValueError(f"{rd} K={ck['K']} != cohort K={bundle['K']}")
        models[ck.get("model_type", "tree")] = build_model(ck, bundle, device)
    series = ["real"] + list(models.keys())
    print(f"[divmulti] cohort K={bundle['K']}; {len(batches)} batches; "
          f"series: {', '.join(series)}")

    # gather per-batch alpha samples and beta means
    alpha = {s: {m: [] for m in ["richness", "shannon", "simpson"]} for s in series}
    beta_rows = []
    for bi, bid in enumerate(batches):
        idx = np.where(b_all.numpy() == bid)[0]
        if len(idx) > args.cap:
            idx = rng.choice(idx, args.cap, replace=False)
        real_c = counts_all[idx].numpy()
        ar = alpha_div(real_c)
        for m in ["richness", "shannon", "simpson"]:
            alpha["real"][m].append(ar[m])
        rp = real_c / real_c.sum(1, keepdims=True)
        mb = min(150, len(rp)); ri = rng.choice(len(rp), mb, replace=False)
        bc_rr = bray_curtis(rp[ri], rp[ri])[np.triu_indices(mb, 1)].mean()
        row = {"batch": blabels[bi], "n": len(idx), "bc_real_real": bc_rr}
        for mt, model in models.items():
            _, gc = model.generate(int(bid), len(idx), mode="vamp",
                                   vamp_counts=counts_all, vamp_b=b_all, return_counts=True)
            gc = gc.cpu().numpy(); ag = alpha_div(gc)
            for m in ["richness", "shannon", "simpson"]:
                alpha[mt][m].append(ag[m])
            gp = gc / gc.sum(1, keepdims=True)
            gi = rng.choice(len(gp), mb, replace=False)
            row[f"bc_real_gen_{mt}"] = bray_curtis(rp[ri], gp[gi]).mean()
        beta_rows.append(row)

    bdf = pd.DataFrame(beta_rows); stamp_df(bdf).to_csv(out / "diversity_multi.csv", index=False)

    # ── FIG 1: alpha by batch — grouped bars (median ± IQR) ─────────────────────
    metrics = ["richness", "shannon", "simpson"]
    nser = len(series); x = np.arange(len(batches)); w = 0.8 / nser
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(11, 1.6 * len(batches)), 11))
    for ax, m in zip(axes, metrics):
        for i, s in enumerate(series):
            med = [np.median(v) for v in alpha[s][m]]
            q1  = [np.percentile(v, 25) for v in alpha[s][m]]
            q3  = [np.percentile(v, 75) for v in alpha[s][m]]
            yerr = np.vstack([np.array(med) - np.array(q1), np.array(q3) - np.array(med)])
            ax.bar(x + i * w, med, w, yerr=yerr, capsize=2, alpha=.85,
                   color=COL.get(s, "k"), label=(NICE.get(s, s) if s != "real" else "real"))
        ax.set_xticks(x + w * (nser - 1) / 2); ax.set_xticklabels(blabels, rotation=35,
                                                                  ha="right", fontsize=8)
        ax.set_ylabel(m); ax.set_title(f"{m} by batch (median ± IQR)")
    axes[0].legend(ncol=nser, fontsize=8, loc="upper right")
    fig.suptitle("Alpha diversity by batch — real vs generators", y=1.0, fontsize=14)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "alpha_by_batch_multi.png", dpi=130, bbox_inches="tight")

    # ── FIG 2: beta by batch — real–real reference vs real–gen per model ────────
    gen_series = list(models.keys())
    nb = 1 + len(gen_series); w = 0.8 / nb
    fig, ax = plt.subplots(figsize=(max(10, 1.5 * len(batches)), 5))
    ax.bar(x, bdf["bc_real_real"], w, color=COL["real"], alpha=.85, label="real–real (ref)")
    for i, mt in enumerate(gen_series, start=1):
        ax.bar(x + i * w, bdf[f"bc_real_gen_{mt}"], w, color=COL.get(mt, "k"), alpha=.85,
               label=f"real–gen {NICE.get(mt, mt)}")
    ax.set_xticks(x + w * (nb - 1) / 2); ax.set_xticklabels(blabels, rotation=35,
                                                            ha="right", fontsize=8)
    ax.set_ylabel("mean Bray–Curtis")
    ax.set_title("Beta diversity by batch — real–gen close to real–real ⇒ good match")
    ax.legend(ncol=nb, fontsize=8)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "beta_by_batch_multi.png", dpi=130, bbox_inches="tight")

    print("\n=== per-batch mean Bray–Curtis (real–real vs real–gen) ===")
    print(bdf.round(3).to_string(index=False))
    print(f"\n[divmulti] wrote alpha_by_batch_multi.png, beta_by_batch_multi.png, "
          f"diversity_multi.csv to {out}")


if __name__ == "__main__":
    main()

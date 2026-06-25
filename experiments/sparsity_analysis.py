#!/usr/bin/env python
"""
sparsity_analysis.py — how well does the model reproduce the ZERO structure of
real microbiome counts?

Microbiome data is highly sparse (most taxa absent from most samples).  The tree-
ratio decoder alone produces a strictly-positive composition, so sparsity comes
entirely from the per-taxon Bernoulli hurdle gate.  This script compares, on
Multinomial counts at the model's depth:

    real   vs   generated (gate ON)   vs   generated (gate OFF)

across: overall zero fraction, per-sample richness / #zeros, per-taxon
prevalence (detection rate) scatter + correlation, and the sorted prevalence
spectrum (core ↔ rare taxa).

Usage:
    python experiments/sparsity_analysis.py --run outputs/treevae/default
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

REAL_C, GATE_C, NOGATE_C = "#3b75af", "#2ca02c", "#d62728"


def gen_pooled(model, bundle, batches, cap, apply_gate, device, rng):
    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    out = []
    for bid in batches:
        idx = np.where(b_all.numpy() == bid)[0]
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        _, gc = model.generate(int(bid), len(idx), mode="vamp",
                               vamp_counts=counts_all, vamp_b=b_all,
                               return_counts=True, apply_gate=apply_gate)
        out.append(gc.cpu().numpy())
    return np.concatenate(out)


def real_pooled(bundle, batches, cap, rng):
    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    out = []
    for bid in batches:
        idx = np.where(b_all.numpy() == bid)[0]
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        out.append(counts_all[idx].numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--top-batches", type=int, default=12)
    ap.add_argument("--cap", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run = ROOT / args.run
    out_dir = ROOT / (args.out_dir or (args.run + "/sparsity"))
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)

    log, logfile = setup_logging("sparsity_" + Path(args.run.rstrip("/")).name)
    log_context(log, args=vars(args))
    ckpt = torch.load(run / "best_model.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    log.info(f"run: {run}  out_dir: {out_dir}  batch_mode: {cfg.get('batch_mode','fixed')}")
    bundle = load_bundle(cfg, ROOT)
    model = TreeRatioVAE(
        n_nodes=bundle["n_nodes"], K=bundle["K"], n_batches=bundle["n_batches"],
        left_mask=bundle["left_mask"], parent_mask=bundle["parent_mask"],
        latent_dim=cfg["latent_dim"], hidden=cfg["hidden"], n_layers=cfg["n_layers"],
        count_depth=cfg["count_depth"],
        batch_mode=cfg.get("batch_mode", "fixed"), re_dim=cfg.get("re_dim", 16),
        n_labels=ckpt.get("n_labels", bundle.get("n_labels", 1)),
        uz_type=ckpt.get("uz_type", cfg.get("uz_type", "film")),
        zu_prior_scale=cfg.get("zu_prior_scale", 0.0),
        learn_zu_prior_scale=cfg.get("learn_zu_prior_scale", False),
        kl_z_weight=cfg.get("kl_z_weight", 1.0),
        psi_explicit_effects=cfg.get("psi_explicit_effects", False),
        psi_noise_rank=cfg.get("psi_noise_rank", 8)).to(device)
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    K = bundle["K"]
    uniq, cnt = np.unique(bundle["b_n"].numpy(), return_counts=True)
    batches = list(uniq[np.argsort(cnt)[::-1]][: args.top_batches])

    real = real_pooled(bundle, batches, args.cap, np.random.default_rng(args.seed))
    gate = gen_pooled(model, bundle, batches, args.cap, True, device, np.random.default_rng(args.seed))
    nog  = gen_pooled(model, bundle, batches, args.cap, False, device, np.random.default_rng(args.seed))
    sets = {"real": real, "gen (gate)": gate, "gen (no gate)": nog}
    cols = {"real": REAL_C, "gen (gate)": GATE_C, "gen (no gate)": NOGATE_C}

    # ── summary table ───────────────────────────────────────────────────────────
    def rich(c):  return (c > 0).sum(1)
    def prev(c):  return (c > 0).mean(0)
    rows = []
    prev_real = prev(real)
    for name, c in sets.items():
        pv = prev(c)
        rows.append(dict(
            dataset=name,
            zero_fraction=float((c == 0).mean()),
            mean_richness=float(rich(c).mean()),
            median_richness=float(np.median(rich(c))),
            prevalence_MAE=float(np.abs(pv - prev_real).mean()),
            prevalence_pearson=float(np.corrcoef(pv, prev_real)[0, 1]),
        ))
    summ = pd.DataFrame(rows)
    stamp_df(summ).to_csv(out_dir / "sparsity_summary.csv", index=False)
    print(summ.round(4).to_string(index=False))

    # ── Fig 1: per-taxon prevalence (scatter + sorted spectrum) ─────────────────
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    for name in ["gen (gate)", "gen (no gate)"]:
        ax[0].scatter(prev_real, prev(sets[name]), s=12, alpha=.5, color=cols[name],
                      label=f"{name} (r={summ.set_index('dataset').loc[name,'prevalence_pearson']:.3f})")
    ax[0].set_xlabel("real per-taxon prevalence"); ax[0].set_ylabel("generated prevalence")
    ax[0].set_title("Per-taxon detection rate (vs real)"); ax[0].legend(fontsize=8)
    for name, c in sets.items():
        ax[1].plot(np.sort(prev(c))[::-1], color=cols[name], lw=2, label=name)
    ax[1].set_xlabel("taxon rank"); ax[1].set_ylabel("prevalence")
    ax[1].set_title("Prevalence spectrum (core → rare)"); ax[1].legend(fontsize=8)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "sparsity_prevalence.png", dpi=130, bbox_inches="tight")

    # ── Fig 2: per-sample richness distribution + zero fraction ─────────────────
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    data = [rich(sets[n]) for n in sets]
    parts = ax[0].violinplot(data, showmeans=True, showextrema=False)
    for pc, n in zip(parts["bodies"], sets):
        pc.set_facecolor(cols[n]); pc.set_alpha(.6)
    ax[0].set_xticks(range(1, len(sets) + 1)); ax[0].set_xticklabels(list(sets), fontsize=9)
    ax[0].set_ylabel(f"per-sample richness (of K={K})")
    ax[0].set_title("Per-sample richness (#non-zero taxa)")
    ax[1].bar(range(len(sets)), summ["zero_fraction"], color=[cols[n] for n in sets], alpha=.8)
    ax[1].set_xticks(range(len(sets))); ax[1].set_xticklabels(list(sets), fontsize=9)
    ax[1].set_ylabel("fraction of zero entries"); ax[1].set_title("Overall sparsity (zero fraction)")
    for i, z in enumerate(summ["zero_fraction"]):
        ax[1].annotate(f"{z:.2f}", (i, z + 0.01), ha="center", fontsize=9)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "sparsity_richness.png", dpi=130, bbox_inches="tight")

    print(f"\n[treevae] wrote sparsity_summary.csv, sparsity_prevalence.png, "
          f"sparsity_richness.png to {out_dir}")


if __name__ == "__main__":
    main()

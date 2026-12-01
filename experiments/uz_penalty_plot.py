#!/usr/bin/env python
"""
uz_penalty_plot.py — MrVI-style u->z sample-effect ("penalty") analysis for the
batch (s_n) covariate.

In this model z = uz(u, s) = z_base + eps_n, where eps_n is the batch-specific
delta from the u->z module (FiLM / linear / mlp / attention).  ||eps_n|| is the
magnitude of the sample effect — exactly the quantity MrVI regularises (cf.
LightweightUZ.embedding_penalty L2 on the sample embeddings).  A large ||eps||
for a batch means the model attributes a big shift in microbiome composition to
that label; ~0 means the label is treated like the unconditional baseline.

Counterfactual convention (MrVI): a FIXED reference population of real-cell
latents u is pushed through uz under each batch label, so effects are compared
on the same cells.

Three panels (one figure, <run>/uz_penalty/uz_penalty.png):
  (a) per-batch mean ||eps|| (the penalty), ranked, annotated with n samples.
  (b) realised per-sample ||eps|| using each sample's OWN batch label (boxes,
      top batches by n) — the effect actually applied in training.
  (c) batch x batch counterfactual distance matrix mean_u ||eps(s)-eps(s')||,
      hierarchically clustered (MrVI sample-sample distance heatmap).

Outputs:
  uz_penalty.png
  uz_penalty.csv              per-batch n, mean/median ||eps||
  uz_counterfactual_dist.csv  batch x batch counterfactual distance matrix

Usage:
    python experiments/uz_penalty_plot.py --run outputs/treevae/default
    python experiments/uz_penalty_plot.py --run outputs/treevae/default \
        --ref 2000 --top 30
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
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform
except Exception:                                            # pragma: no cover
    linkage = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", default=None, help="output dir (default <run>/uz_penalty)")
    ap.add_argument("--ref", type=int, default=2000,
                    help="reference population size (real-cell u's pushed through uz)")
    ap.add_argument("--top", type=int, default=25,
                    help="batches (by sample count) to show in (b) and the heatmap")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    log, logfile = setup_logging("uz_penalty")
    log_context(log, args=vars(args))
    ckpt = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
    bundle = load_bundle(ckpt["config"], ROOT)
    model = build_model(ckpt, bundle, device="cpu")
    rng = np.random.default_rng(args.seed)

    if model.uz is None:
        log.error("model has no u->z module (unconditional): nothing to plot. "
                  "Train with a multi-level label_col (e.g. batch).")
        return
    uz_type = getattr(model, "uz_type", "?")
    log.info(f"uz module: {type(model.uz).__name__} (uz_type={uz_type})  "
             f"n_levels={getattr(model, 'n_levels', 1)}")

    md = bundle["metadata"].reset_index(drop=True)
    counts_t = bundle["dataset"].counts
    # The modelled covariate s_n IS the batch (see src/treevae/model.py), so the
    # u->z residual eps measures the BATCH effect on the latent, per study.
    b_n = bundle["b_n"]
    s_n = b_n.numpy()
    idx2lab = (md.drop_duplicates("batch_idx").set_index("batch_idx")["batch_label"]
               .to_dict())
    lab_count = pd.Series(s_n).value_counts().to_dict()

    # reference population of real-cell latents u (debatched posterior mean)
    N = counts_t.shape[0]
    ref_idx = rng.choice(N, min(args.ref, N), replace=False)
    with torch.no_grad():
        U = model.encode_u(counts_t[ref_idx], b_n[ref_idx])          # (R, L)

    # eps(s) for every present label over the SAME reference u's
    present = sorted(lab_count.keys())
    L = U.shape[1]
    E = np.zeros((len(present), len(ref_idx), L), dtype=np.float32)
    with torch.no_grad():
        for i, s in enumerate(present):
            s_t = torch.full((len(ref_idx),), int(s), dtype=torch.long)
            _, eps = model.uz(U, s_t)
            E[i] = eps.numpy()
    eps_norm = np.linalg.norm(E, axis=2)                              # (S, R)

    # ── per-batch penalty table ─────────────────────────────────────────────
    rows = []
    for i, s in enumerate(present):
        rows.append(dict(level_idx=int(s), batch=idx2lab.get(s, f"batch{s}"),
                         n=int(lab_count.get(s, 0)),
                         eps_mean=float(eps_norm[i].mean()),
                         eps_median=float(np.median(eps_norm[i])),
                         eps_std=float(eps_norm[i].std())))
    pen = pd.DataFrame(rows).sort_values("eps_mean", ascending=False).reset_index(drop=True)

    out = Path(args.out_dir) if args.out_dir else run / "uz_penalty"
    out.mkdir(parents=True, exist_ok=True)
    stamp_df(pen).to_csv(out / "uz_penalty.csv", index=False)

    # realised per-sample ||eps|| using each sample's OWN label (for panel b)
    top_labels = [s for s, _ in sorted(lab_count.items(), key=lambda kv: -kv[1])][:args.top]
    pos_in_present = {s: i for i, s in enumerate(present)}
    realised = {}                                                    # batch -> array
    with torch.no_grad():
        for s in top_labels:
            sel = np.where(s_n == s)[0]
            if len(sel) > args.ref:
                sel = rng.choice(sel, args.ref, replace=False)
            u_s = model.encode_u(counts_t[sel], b_n[sel])
            _, eps = model.uz(u_s, torch.full((len(sel),), int(s), dtype=torch.long))
            realised[idx2lab.get(s, f"batch{s}")] = np.linalg.norm(eps.numpy(), axis=1)

    # ── batch x batch counterfactual distance (top labels) ────────────────
    top_pos = [pos_in_present[s] for s in top_labels]
    top_names = [idx2lab.get(s, f"batch{s}") for s in top_labels]
    Et = E[top_pos]                                                  # (T, R, L)
    T = len(top_labels)
    D = np.zeros((T, T), dtype=np.float32)
    for i in range(T):
        diff = Et - Et[i][None]                                      # (T, R, L)
        D[i] = np.linalg.norm(diff, axis=2).mean(1)
    # cluster order
    if linkage is not None and T > 2:
        order = leaves_list(linkage(squareform((D + D.T) / 2, checks=False),
                                    method="average"))
    else:
        order = np.arange(T)
    Do = D[np.ix_(order, order)]
    names_o = [top_names[i] for i in order]
    stamp_df(pd.DataFrame(D, index=top_names, columns=top_names)).to_csv(
        out / "uz_counterfactual_dist.csv")

    # ── collapse diagnostics: is the s_n signal actually used? ─────────────────
    # Two ways s_n can be "collapsed":
    #   (1) magnitude collapse  — ||eps|| ~ 0 vs the latent scale ||u||.
    #   (2) label collapse      — eps is the SAME for every batch (no
    #       per-label differentiation); detected by the between-label spread and
    #       the off-diagonal counterfactual distance.  Label collapse is the one
    #       that matters: a large but label-constant eps still carries no s_n
    #       signal.
    mean_u   = float(U.norm(dim=1).mean())
    mean_eps = float(eps_norm.mean())
    # per-batch MEAN eps vector, then how much those vectors vary across labels
    mu_s      = E.mean(1)                                         # (S, L)
    grand     = mu_s.mean(0, keepdims=True)                       # (1, L) shared part
    between   = float(np.linalg.norm(mu_s - grand, axis=1).mean())  # label-varying part
    offdiag   = D[~np.eye(T, dtype=bool)]
    sep       = float(offdiag.mean())                            # mean counterfactual dist
    sep_ratio = sep / (mean_eps + 1e-9)                          # label sep / effect size
    btw_ratio = between / (mean_eps + 1e-9)                      # varying / total effect
    verdict = ("COLLAPSED (no per-label signal)" if sep_ratio < 0.02 else
               "weak" if sep_ratio < 0.10 else "healthy")
    log.info("── s_n collapse check ──────────────────────────────")
    log.info(f"  mean ||u||                         = {mean_u:.3f}")
    log.info(f"  mean ||eps||  (effect size)        = {mean_eps:.3f}  "
             f"(eps/u = {mean_eps/ (mean_u+1e-9):.2f})")
    log.info(f"  between-label eps spread           = {between:.3f}  "
             f"(varying/effect = {btw_ratio:.3f})")
    log.info(f"  mean batch×batch counterfactual = {sep:.3f}  "
             f"(separation/effect = {sep_ratio:.3f})")
    log.info(f"  VERDICT: s_n signal is {verdict}")
    stamp_df(pd.DataFrame([dict(mean_u=mean_u, mean_eps=mean_eps, between_label=between,
                       counterfactual_sep=sep, sep_ratio=sep_ratio,
                       between_ratio=btw_ratio, verdict=verdict)])).to_csv(
        out / "uz_collapse_check.csv", index=False)

    # ── figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.2])

    # (a) ranked per-batch penalty
    axa = fig.add_subplot(gs[0, 0])
    show = pen.head(args.top).iloc[::-1]
    yy = np.arange(len(show))
    axa.barh(yy, show.eps_mean, color="#3b75af")
    axa.errorbar(show.eps_mean, yy, xerr=show.eps_std, fmt="none",
                 ecolor="#888", elinewidth=.7, capsize=2)
    axa.set_yticks(yy)
    axa.set_yticklabels([f"{d}  (n={n})" for d, n in zip(show.batch, show.n)],
                        fontsize=7)
    axa.set_xlabel("mean ||eps||  (u→z batch penalty)")
    axa.set_title(f"(a) per-batch effect magnitude — top {args.top}", fontsize=10)

    # (b) realised per-sample distribution
    axb = fig.add_subplot(gs[0, 1])
    order_b = sorted(realised, key=lambda k: -np.median(realised[k]))
    axb.boxplot([realised[k] for k in order_b], vert=False, showfliers=False,
                patch_artist=True,
                boxprops=dict(facecolor="#ef8636", alpha=.6))
    axb.set_yticks(np.arange(1, len(order_b) + 1)); axb.set_yticklabels(order_b, fontsize=7)
    axb.set_xlabel("per-sample ||eps||  (own label)")
    axb.set_title("(b) realised penalty by batch", fontsize=10)

    # (c) counterfactual distance heatmap
    axc = fig.add_subplot(gs[0, 2])
    im = axc.imshow(Do, cmap="magma", aspect="auto")
    axc.set_xticks(np.arange(T)); axc.set_xticklabels(names_o, rotation=90, fontsize=6)
    axc.set_yticks(np.arange(T)); axc.set_yticklabels(names_o, fontsize=6)
    axc.set_title("(c) batch×batch counterfactual\ndistance (clustered)", fontsize=10)
    fig.colorbar(im, ax=axc, fraction=.046, pad=.04, label="mean ||eps(s)-eps(s')||")

    fig.suptitle(f"u→z batch penalty — {type(model.uz).__name__} "
                 f"(uz_type={uz_type}, ref={len(ref_idx)} cells)  |  "
                 f"s_n signal: {verdict}  (sep/effect={sep_ratio:.3f})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    stamp_fig(fig); fig.savefig(out / "uz_penalty.png", dpi=120); plt.close(fig)

    log.info("top batches by u→z penalty:\n" +
             pen.head(10)[["batch", "n", "eps_mean", "eps_std"]].to_string(index=False))
    log.info(f"wrote {out/'uz_penalty.png'}, uz_penalty.csv, uz_counterfactual_dist.csv")


if __name__ == "__main__":
    main()

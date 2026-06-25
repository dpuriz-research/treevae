#!/usr/bin/env python
"""
evaluate_downstream.py — Augmentation utility (AUPRC), TaxaPLN-style, on cMD.

Does generative augmentation help a downstream disease classifier?  Following
TaxaPLN (arXiv 2507.03588): a binary disease-vs-healthy task, CLR features,
repeated stratified K-fold CV, scored by AUPRC (Average Precision — robust to the
class imbalance).  We compare NO augmentation against augmenting the training fold
with each generator (Tree VAE / tree-free / MB-GAN) at ratio β.

Augmentation is label- and batch-aware and leakage-free: for each class, synthetic
samples are drawn ONLY from that class's TRAINING samples —
  • VAEs    : VAMP (encode a real class-c training sample → z → decode to its
              batch), so the synthetic sample inherits the class composition;
  • MB-GAN  : has no encoder, so it samples from the prior conditioned on the
              class's batches (label-agnostic) — i.e. it cannot do covariate-aware
              augmentation, which is exactly the limitation this comparison exposes.

Classifiers: Logistic Regression, Random Forest, MLP, HistGradientBoosting
(sklearn stand-in for XGBoost, which isn't installed).

Usage:
    python experiments/evaluate_downstream.py \
        --runs outputs/treevae/default,outputs/treevae/default_flat,outputs/treevae/default_mbgan \
        --positive IBD --beta 2 --repeats 5 --out-dir outputs/treevae/downstream_ibd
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

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

NICE = {"tree": "Tree VAE", "flat": "Tree-free", "mbgan": "MB-GAN"}
MODEL_C = {"none": "#7f7f7f", "tree": "#2ca02c", "flat": "#d62728", "mbgan": "#9467bd"}


def clr(counts, eps=1e-6):
    p = counts / counts.sum(1, keepdims=True).clip(1e-9)
    L = np.log(np.clip(p, eps, None))
    return L - L.mean(1, keepdims=True)


def make_classifiers():
    return {
        "LogReg": lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RF":     lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                 class_weight="balanced"),
        "MLP":    lambda: MLPClassifier(hidden_layer_sizes=(128,), max_iter=300,
                                        early_stopping=True),
        "HistGBM": lambda: HistGradientBoostingClassifier(max_iter=200),
    }


def augment(model, mtype, counts_t, b_t, y, beta, depth, rng, device):
    """Return (aug_counts (np), aug_y (np)) generated from the given class pool."""
    aug_c, aug_y = [], []
    for c in (0, 1):
        idx = np.where(y == c)[0]
        if len(idx) < 5:
            continue
        pool_c = counts_t[idx]
        pool_b = b_t[idx]
        n_aug  = int(beta * len(idx))
        tgt_b  = pool_b[rng.integers(0, len(pool_b), size=n_aug)].cpu().numpy()
        for bid in np.unique(tgt_b):
            nb = int((tgt_b == bid).sum())
            _, gc = model.generate(int(bid), nb, mode="vamp",
                                   vamp_counts=pool_c, vamp_b=pool_b,
                                   return_counts=True, depth=depth)
            aug_c.append(gc.cpu().numpy())
        aug_y.append(np.full(n_aug, c))
    if not aug_c:
        return np.empty((0, counts_t.shape[1])), np.empty(0, int)
    return np.concatenate(aug_c), np.concatenate(aug_y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated run dirs (tree/flat/mbgan)")
    ap.add_argument("--positive", default="IBD", help="positive disease label (vs 'healthy')")
    ap.add_argument("--negative", default="healthy")
    ap.add_argument("--beta", type=float, default=2.0, help="augmentation ratio")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-neg", type=int, default=5000, help="cap negatives for speed")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dirs = [ROOT / r.strip() for r in args.runs.split(",") if r.strip()]
    out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device); rng = np.random.default_rng(args.seed)
    log, logfile = setup_logging("evaluate_downstream")
    log_context(log, args=vars(args))

    ckpt0 = torch.load(run_dirs[0] / "best_model.pt", map_location=device, weights_only=False)
    bundle = load_bundle(ckpt0["config"], ROOT)
    depth  = ckpt0["config"]["count_depth"]
    counts = bundle["dataset"].counts                      # (N,K) tensor
    b_n    = bundle["b_n"]
    labels = bundle["metadata"]["sample_label"].astype(str).values

    pos = np.array([args.positive in l.split(";") for l in labels])
    neg = np.array([args.negative in l.split(";") for l in labels])
    keep = np.where(pos | neg)[0]
    y_all = pos[keep].astype(int)
    if args.max_neg and (y_all == 0).sum() > args.max_neg:
        neg_idx = np.where(y_all == 0)[0]
        drop = rng.choice(neg_idx, (y_all == 0).sum() - args.max_neg, replace=False)
        mask = np.ones(len(keep), bool); mask[drop] = False
        keep, y_all = keep[mask], y_all[mask]
    counts_k = counts[keep]; b_k = b_n[keep]
    print(f"[downstream] {args.positive} vs {args.negative}: "
          f"{int(y_all.sum())} pos / {int((y_all==0).sum())} neg  (K={bundle['K']})")

    models = {}
    for rd in run_dirs:
        ck = torch.load(rd / "best_model.pt", map_location=device, weights_only=False)
        mt = ck.get("model_type", "tree")
        models[mt] = build_model(ck, bundle, device)
    conditions = ["none"] + list(models.keys())
    clfs = make_classifiers()

    rows = []
    for rep in range(args.repeats):
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + rep)
        for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y_all)), y_all)):
            Xtr_c, ytr = counts_k[tr], y_all[tr]
            Xte = clr(counts_k[te].numpy()); yte = y_all[te]
            btr = b_k[tr]
            # pre-generate augmentation per model for this fold
            aug = {"none": (np.empty((0, bundle["K"])), np.empty(0, int))}
            for mt, model in models.items():
                aug[mt] = augment(model, mt, Xtr_c.to(device), btr, ytr,
                                  args.beta, depth, rng, device)
            base_clr = clr(Xtr_c.numpy())
            for cond in conditions:
                ac, ay = aug[cond]
                X = np.vstack([base_clr, clr(ac)]) if len(ac) else base_clr
                yy = np.concatenate([ytr, ay]) if len(ac) else ytr
                for cname, ctor in clfs.items():
                    clf = ctor()
                    clf.fit(X, yy)
                    proba = clf.predict_proba(Xte)[:, 1]
                    ap_score = average_precision_score(yte, proba)
                    rows.append(dict(rep=rep, fold=fold, condition=cond,
                                     classifier=cname, auprc=ap_score))
        print(f"[downstream] repeat {rep+1}/{args.repeats} done")

    raw = pd.DataFrame(rows)
    stamp_df(raw).to_csv(out / "downstream_raw.csv", index=False)
    summ = (raw.groupby(["classifier", "condition"])["auprc"]
            .agg(["mean", "std"]).reset_index())
    summ["label"] = summ["condition"].map(lambda c: NICE.get(c, c) if c != "none" else "no-aug")
    stamp_df(summ).to_csv(out / "downstream_summary.csv", index=False)

    # wide table: classifier × condition
    piv = summ.pivot(index="classifier", columns="condition", values="mean")
    order = [c for c in ["none"] + list(models.keys()) if c in piv.columns]
    piv = piv[order].rename(columns=lambda c: NICE.get(c, "no-aug" if c == "none" else c))
    print(f"\n=== AUPRC ({args.positive} vs {args.negative}, β={args.beta}, "
          f"{args.folds}-fold × {args.repeats}) — mean over folds ===")
    print(piv.round(4).to_string())
    base = summ[summ.condition == "none"].set_index("classifier")["mean"]
    print("\nΔ vs no-aug (mean AUPRC gain):")
    for mt in models:
        d = (summ[summ.condition == mt].set_index("classifier")["mean"] - base)
        print(f"  {NICE.get(mt, mt):10s}: " +
              "  ".join(f"{c}{'+' if v>=0 else ''}{v:.4f}" for c, v in d.items()))

    # ── figure: grouped bars per classifier ────────────────────────────────────
    clf_names = list(clfs.keys())
    x = np.arange(len(clf_names)); w = 0.8 / len(conditions)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, cond in enumerate(conditions):
        means = [summ[(summ.classifier == c) & (summ.condition == cond)]["mean"].values[0]
                 for c in clf_names]
        stds = [summ[(summ.classifier == c) & (summ.condition == cond)]["std"].values[0]
                for c in clf_names]
        lab = "no-aug" if cond == "none" else NICE.get(cond, cond)
        ax.bar(x + i * w, means, w, yerr=stds, capsize=2,
               color=MODEL_C.get(cond, "k"), alpha=.85, label=lab)
    ax.set_xticks(x + w * (len(conditions) - 1) / 2); ax.set_xticklabels(clf_names)
    ax.set_ylabel("AUPRC"); ax.legend(ncol=len(conditions), fontsize=8)
    ax.set_title(f"Downstream augmentation utility — {args.positive} vs {args.negative} "
                 f"(AUPRC, β={args.beta}, {args.folds}×{args.repeats} CV)")
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "downstream_auprc.png", dpi=130, bbox_inches="tight")
    print(f"\n[downstream] wrote downstream_raw.csv, downstream_summary.csv, "
          f"downstream_auprc.png to {out}")


if __name__ == "__main__":
    main()

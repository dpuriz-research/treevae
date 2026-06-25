#!/usr/bin/env python
"""
evaluate_separation.py — Supervised separation of samples (disease or age).

Unsupervised ordination (PCoA) buries phenotype/age axes because they are a small
fraction of total compositional variance.  To SHOW the separation we use a
supervised projection (PLS-DA on CLR features) and report honest cross-validated
discrimination (stratified K-fold, no leakage).

Two modes:
  BINARY  (--positive DIS): a disease vs healthy (token match); AUROC + AUPRC;
          optional --within-study to keep only studies with both classes.
  MULTI   (--target-col COL, e.g. age_category): multi-class PLS-DA coloured by
          class; macro one-vs-rest AUROC; per-class OVR-AUROC bars.

If generator runs are passed, label-aware synthetic samples are projected into the
SAME PLS space and classified by the real-trained model (does the generator
reproduce the separation?).

Usage:
    python experiments/evaluate_separation.py --runs <m1,m2,m3> \
        --positive CRC --within-study --out-dir outputs/treevae/eval/separation_crc_cmd
    python experiments/evaluate_separation.py --runs <m1,m2,m3> \
        --target-col age_category --out-dir outputs/treevae/eval/separation_age_cmd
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

from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

NICE = {"tree": "Tree-LTN", "flat": "Flat-Multinom", "mbgan": "MB-GAN",
        "dm_tree": "DM-tree", "dm_flat": "DM-flat"}
BIN_C = {0: "#3b75af", 1: "#d62728"}


def clr(counts, eps=1e-6):
    p = counts / counts.sum(1, keepdims=True).clip(1e-9)
    L = np.log(np.clip(p, eps, None)); return L - L.mean(1, keepdims=True)


def gen_class(model, pool_c, pool_b, n, depth, rng):
    seeds = rng.integers(0, len(pool_c), n)
    sb = pool_b[seeds].cpu().numpy(); out = []
    for bid in np.unique(sb):
        nb = int((sb == bid).sum())
        _, gc = model.generate(int(bid), nb, mode="vamp", vamp_counts=pool_c,
                               vamp_b=pool_b, return_counts=True, depth=depth)
        out.append(gc.cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--positive", default=None, help="binary mode: disease vs --negative")
    ap.add_argument("--negative", default="healthy")
    ap.add_argument("--target-col", default=None, help="multiclass mode: metadata column")
    ap.add_argument("--within-study", action="store_true")
    ap.add_argument("--min-class", type=int, default=10)
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    assert args.positive or args.target_col, "pass --positive (binary) or --target-col (multiclass)"
    multiclass = args.target_col is not None

    run_dirs = [ROOT / r.strip() for r in args.runs.split(",") if r.strip()]
    out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device); rng = np.random.default_rng(args.seed)
    log, logfile = setup_logging("evaluate_separation")
    log_context(log, args=vars(args))

    ck0 = torch.load(run_dirs[0] / "best_model.pt", map_location=device, weights_only=False)
    bundle = load_bundle(ck0["config"], ROOT); depth = ck0["config"]["count_depth"]
    counts = bundle["dataset"].counts; b_n = bundle["b_n"]
    labels = bundle["metadata"]["sample_label"].astype(str).values
    study  = bundle["metadata"]["batch_label"].astype(str).values

    # ── build label set ────────────────────────────────────────────────────────
    if multiclass:
        col = bundle["metadata"][args.target_col].fillna("unknown").astype(str).values
        keep_mask = col != "unknown"
        # drop tiny classes
        vc = pd.Series(col[keep_mask]).value_counts()
        big = set(vc[vc >= max(args.min_class, 30)].index)
        keep_mask &= np.isin(col, list(big))
        classnames = sorted(big)
        cmap = {c: i for i, c in enumerate(classnames)}
        y_full = np.array([cmap.get(c, -1) for c in col])
        title = f"{args.target_col}"
    else:
        pos = np.array([args.positive in l.split(";") for l in labels])
        neg = np.array([args.negative in l.split(";") for l in labels])
        keep_mask = pos | neg
        y_full = pos.astype(int)
        classnames = [args.negative, args.positive]
        title = f"{args.positive} vs {args.negative}"
        if args.within_study:
            good = [s for s in np.unique(study[keep_mask])
                    if (y_full[(study == s) & keep_mask] == 1).sum() >= args.min_class
                    and (y_full[(study == s) & keep_mask] == 0).sum() >= args.min_class]
            keep_mask = keep_mask & np.isin(study, good)
            print(f"[sep] within-study: {len(good)} studies {sorted(good)}")

    keep = np.where(keep_mask)[0]
    Xc = clr(counts[keep].numpy()); y = y_full[keep]
    b_k = b_n[keep]
    n_classes = len(classnames)
    dist = {classnames[i]: int((y == i).sum()) for i in range(n_classes)}
    print(f"[sep] {title}: {dist}")

    # ── honest cross-validated discrimination ──────────────────────────────────
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    lr = LogisticRegression(max_iter=3000, class_weight="balanced")
    proba = cross_val_predict(lr, Xc, y, cv=skf, method="predict_proba")
    if multiclass:
        auroc = roc_auc_score(y, proba, multi_class="ovr", average="macro")
        ovr = {classnames[i]: roc_auc_score((y == i).astype(int), proba[:, i])
               for i in range(n_classes)}
        print(f"[sep] CV macro-AUROC={auroc:.3f}  per-class={ {k: round(v,2) for k,v in ovr.items()} }")
    else:
        auroc = roc_auc_score(y, proba[:, 1]); auprc = average_precision_score(y, proba[:, 1])
        print(f"[sep] CV AUROC={auroc:.3f}  AUPRC={auprc:.3f}")

    # ── PLS-DA projection (one-hot for multiclass) ─────────────────────────────
    Y = pd.get_dummies(y).values if multiclass else y.astype(float)
    pls = PLSRegression(n_components=2).fit(Xc, Y)
    S = pls.transform(Xc)
    if not multiclass and np.corrcoef(S[:, 0], y)[0, 1] < 0:
        S[:, 0] *= -1

    # ── FIG 1: real separation ─────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    tab = plt.get_cmap("tab10")
    for i, cn in enumerate(classnames):
        m = y == i
        col_i = BIN_C[i] if not multiclass else tab(i % 10)
        ax[0].scatter(S[m, 0], S[m, 1], s=10, alpha=.5, color=col_i, label=f"{cn} (n={int(m.sum())})")
    ax[0].set_xlabel("PLS-DA 1"); ax[0].set_ylabel("PLS-DA 2"); ax[0].legend(fontsize=7)
    ax[0].set_title(f"{title} — PLS-DA  (CV {'macro-' if multiclass else ''}AUROC={auroc:.2f})")
    if multiclass:
        ax[1].bar(range(n_classes), [ovr[c] for c in classnames], color=[tab(i % 10) for i in range(n_classes)])
        ax[1].axhline(0.5, color="k", ls="--", lw=1); ax[1].set_ylim(0, 1)
        ax[1].set_xticks(range(n_classes)); ax[1].set_xticklabels(classnames, rotation=30, ha="right", fontsize=8)
        ax[1].set_ylabel("one-vs-rest AUROC"); ax[1].set_title("Per-class separability")
    else:
        for i in (0, 1):
            ax[1].hist(proba[y == i, 1], bins=30, density=True, alpha=.55, color=BIN_C[i], label=classnames[i])
        ax[1].axvline(0.5, color="k", ls="--", lw=1); ax[1].legend()
        ax[1].set_xlabel(f"out-of-fold P({args.positive})"); ax[1].set_title(f"CV score (AUPRC={auprc:.2f})")
    sc = "within-study " if (args.within_study and not multiclass) else ""
    fig.suptitle(f"Supervised separation of samples — {title} {sc}(real)", y=1.02, fontsize=13)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "separation_real.png", dpi=130, bbox_inches="tight")

    rows = [dict(target=title, model="real_CV", auroc=round(float(auroc), 4),
                 syn_recovered=np.nan)]

    # ── FIG 2: do generators reproduce the separation? ─────────────────────────
    models = {}
    for rd in run_dirs:
        ck = torch.load(rd / "best_model.pt", map_location=device, weights_only=False)
        models[ck.get("model_type", "tree")] = build_model(ck, bundle, device)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xc, y)
    nM = len(models)
    fig, axes = plt.subplots(1, nM, figsize=(5 * nM, 4.6), squeeze=False)
    for ax2, (mt, model) in zip(axes[0], models.items()):
        syn_c, syn_y = [], []
        for i in range(n_classes):
            pool = np.where(y == i)[0]
            nC = int(min(args.cap, len(pool)))
            gc = gen_class(model, counts[keep][pool].to(device), b_k[pool], nC, depth, rng)
            syn_c.append(gc); syn_y.append(np.full(len(gc), i))
        syn_c = np.concatenate(syn_c); syn_y = np.concatenate(syn_y)
        Xs = clr(syn_c); Ss = pls.transform(Xs)
        if not multiclass and np.corrcoef(S[:, 0], y)[0, 1] < 0:
            Ss[:, 0] *= -1
        recovered = float((clf.predict(Xs) == syn_y).mean())
        rows.append(dict(target=title, model=mt, auroc=np.nan, syn_recovered=round(recovered, 4)))
        for i in range(n_classes):
            col_i = BIN_C[i] if not multiclass else tab(i % 10)
            ax2.scatter(S[y == i, 0], S[y == i, 1], s=7, alpha=.15, color=col_i)
            ms = syn_y == i
            ax2.scatter(Ss[ms, 0], Ss[ms, 1], s=13, alpha=.7, marker="x", color=col_i)
        ax2.set_xlabel("PLS-DA 1"); ax2.set_yticks([])
        ax2.set_title(f"{NICE.get(mt, mt)}\nsyn recovered: {recovered:.2f}", fontsize=9)
    fig.suptitle(f"Do generators reproduce the {title} separation? (synthetic ✕)", y=1.03, fontsize=12)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "separation_synthetic.png", dpi=130, bbox_inches="tight")

    stamp_df(pd.DataFrame(rows)).to_csv(out / "separation_metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"[sep] wrote separation_real.png, separation_synthetic.png, separation_metrics.csv to {out}")


if __name__ == "__main__":
    main()

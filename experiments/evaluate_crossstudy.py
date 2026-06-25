#!/usr/bin/env python
"""
evaluate_crossstudy.py — Cross-study (leave-one-study-out) disease prediction
across the TaxaPLN benchmark cohorts, with generative augmentation.

TaxaPLN (arXiv 2507.03588) only does WITHIN-study cross-validation.  This adds the
harder, more realistic CROSS-study test: train a disease classifier on all-but-one
study and test on the held-out study (LODO), which exposes batch/study transfer.
We ask whether augmenting the training studies with a generator helps generalize,
comparing no-aug vs Tree VAE / tree-free / MB-GAN.

For a disease D (default CRC), within the pooled TaxaPLN cohort:
  positive = D ∈ sample label tokens ;  negative = 'healthy' ; others dropped.
  studies kept = those with ≥ --min-class samples of BOTH classes.
  LODO: for each held-out study, train on the union of the others, test on it.
  Augmentation (leakage-free, label+batch aware): for each TRAIN (study, class),
    VAEs VAMP-generate from that pool conditioned on the study's batch (inherits
    label), MB-GAN samples its prior conditioned on the study's batch.
Scored by AUROC and AUPRC on the held-out study, averaged over studies.

Classifiers: Logistic Regression, Random Forest, MLP, HistGradientBoosting.

Usage:
    python experiments/evaluate_crossstudy.py \
        --runs outputs/treevae/taxapln,outputs/treevae/taxapln_flat,outputs/treevae/taxapln_mbgan \
        --disease CRC --beta 2 --out-dir outputs/treevae/crossstudy_crc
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
from sklearn.metrics import roc_auc_score, average_precision_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

NICE = {"tree": "Tree VAE", "flat": "Tree-free", "mbgan": "MB-GAN"}
MODEL_C = {"none": "#7f7f7f", "tree": "#2ca02c", "flat": "#d62728", "mbgan": "#9467bd"}


def clr(counts, eps=1e-6):
    p = counts / counts.sum(1, keepdims=True).clip(1e-9)
    L = np.log(np.clip(p, eps, None)); return L - L.mean(1, keepdims=True)


def make_classifiers():
    return {
        "LogReg":  lambda: LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RF":      lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                  class_weight="balanced"),
        "MLP":     lambda: MLPClassifier(hidden_layer_sizes=(128,), max_iter=300,
                                         early_stopping=True),
        "HistGBM": lambda: HistGradientBoostingClassifier(max_iter=200),
    }


def augment_studies(model, counts_t, b_t, study_idx, y, train_studies, beta,
                    depth, rng):
    """Synthesize training samples per (study, class), label/batch-aware."""
    aug_c, aug_y = [], []
    for s in train_studies:
        for c in (0, 1):
            sel = np.where((study_idx == s) & (y == c))[0]
            if len(sel) < 5:
                continue
            pool_c = counts_t[sel]; pool_b = b_t[sel]
            n_aug = int(beta * len(sel))
            bid = int(pool_b[0].item())          # all of study s share one batch idx
            _, gc = model.generate(bid, n_aug, mode="vamp", vamp_counts=pool_c,
                                   vamp_b=pool_b, return_counts=True, depth=depth)
            aug_c.append(gc.cpu().numpy()); aug_y.append(np.full(n_aug, c))
    if not aug_c:
        return np.empty((0, counts_t.shape[1])), np.empty(0, int)
    return np.concatenate(aug_c), np.concatenate(aug_y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated run dirs (tree/flat/mbgan)")
    ap.add_argument("--disease", default="CRC")
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--min-class", type=int, default=15,
                    help="min samples per class for a study to enter the LODO set")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dirs = [ROOT / r.strip() for r in args.runs.split(",") if r.strip()]
    out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device); rng = np.random.default_rng(args.seed)
    log, logfile = setup_logging("evaluate_crossstudy")
    log_context(log, args=vars(args))

    ckpt0 = torch.load(run_dirs[0] / "best_model.pt", map_location=device, weights_only=False)
    bundle = load_bundle(ckpt0["config"], ROOT)
    depth  = ckpt0["config"]["count_depth"]
    counts = bundle["dataset"].counts
    b_n    = bundle["b_n"].numpy()
    md     = bundle["metadata"]
    labels = md["sample_label"].astype(str).values
    study  = md["batch_label"].astype(str).values         # study_name per sample

    # binary label for the disease: positive if D in token set, negative if healthy
    tok = [set(l.split(";")) for l in labels]
    is_pos = np.array([args.disease in t for t in tok])
    is_neg = np.array(["healthy" in t for t in tok])
    keep = np.where(is_pos | is_neg)[0]
    y_all = is_pos[keep].astype(int)
    st_all = study[keep]
    b_all  = b_n[keep]
    counts_k = counts[keep]

    # studies with enough of both classes
    studies = []
    for s in pd.unique(st_all):
        ys = y_all[st_all == s]
        if (ys == 1).sum() >= args.min_class and (ys == 0).sum() >= args.min_class:
            studies.append(s)
    if len(studies) < 2:
        raise SystemExit(f"Need ≥2 studies with ≥{args.min_class}/class for {args.disease}; "
                         f"found {studies}")
    print(f"[crossstudy] {args.disease} vs healthy — LODO over {len(studies)} studies:")
    for s in studies:
        m = st_all == s
        print(f"    {s:18s} pos={int(y_all[m].sum()):3d} neg={int((y_all[m]==0).sum()):3d}")

    # study_name -> batch idx (for generation conditioning)
    study_to_bidx = {s: int(b_all[st_all == s][0]) for s in pd.unique(st_all)}
    study_bidx = np.array([study_to_bidx[s] for s in st_all])

    models = {}
    for rd in run_dirs:
        ck = torch.load(rd / "best_model.pt", map_location=device, weights_only=False)
        models[ck.get("model_type", "tree")] = build_model(ck, bundle, device)
    conditions = ["none"] + list(models.keys())
    clfs = make_classifiers()

    rows = []
    for held in studies:                                   # leave-one-study-out
        tr = np.where(st_all != held)[0]
        te = np.where(st_all == held)[0]
        train_studies = list(pd.unique(st_all[tr]))        # all studies in the train fold
        Xte = clr(counts_k[te].numpy()); yte = y_all[te]
        base_clr = clr(counts_k[tr].numpy()); ytr = y_all[tr]
        aug = {"none": (np.empty((0, bundle["K"])), np.empty(0, int))}
        for mt, model in models.items():
            aug[mt] = augment_studies(model, counts_k[tr].to(device),
                                      torch.as_tensor(study_bidx[tr]),
                                      st_all[tr], ytr, train_studies,
                                      args.beta, depth, rng)
        for cond in conditions:
            ac, ay = aug[cond]
            X = np.vstack([base_clr, clr(ac)]) if len(ac) else base_clr
            yy = np.concatenate([ytr, ay]) if len(ac) else ytr
            for cname, ctor in clfs.items():
                clf = ctor(); clf.fit(X, yy)
                proba = clf.predict_proba(Xte)[:, 1]
                rows.append(dict(held_study=held, condition=cond, classifier=cname,
                                 auroc=roc_auc_score(yte, proba),
                                 auprc=average_precision_score(yte, proba),
                                 n_test=len(te)))
        print(f"[crossstudy] held-out {held} done")

    raw = pd.DataFrame(rows); stamp_df(raw).to_csv(out / "crossstudy_raw.csv", index=False)
    summ = (raw.groupby(["classifier", "condition"])[["auroc", "auprc"]]
            .agg(["mean", "std"]).reset_index())
    summ.columns = ["classifier", "condition", "auroc_mean", "auroc_std",
                    "auprc_mean", "auprc_std"]
    stamp_df(summ).to_csv(out / "crossstudy_summary.csv", index=False)

    for metric in ("auroc", "auprc"):
        piv = summ.pivot(index="classifier", columns="condition", values=f"{metric}_mean")
        order = [c for c in conditions if c in piv.columns]
        piv = piv[order].rename(columns=lambda c: "no-aug" if c == "none" else NICE.get(c, c))
        print(f"\n=== cross-study {metric.upper()} ({args.disease} vs healthy, "
              f"LODO over {len(studies)} studies, β={args.beta}) — mean over held-out studies ===")
        print(piv.round(4).to_string())
        base = summ[summ.condition == "none"].set_index("classifier")[f"{metric}_mean"]
        print(f"Δ{metric.upper()} vs no-aug:")
        for mt in models:
            d = summ[summ.condition == mt].set_index("classifier")[f"{metric}_mean"] - base
            print(f"  {NICE.get(mt, mt):10s}: " +
                  "  ".join(f"{c}{'+' if v>=0 else ''}{v:.4f}" for c, v in d.items()))

    # figure: AUROC + AUPRC grouped bars per classifier
    clf_names = list(clfs.keys()); x = np.arange(len(clf_names)); w = 0.8 / len(conditions)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, metric in zip(axes, ("auroc", "auprc")):
        for i, cond in enumerate(conditions):
            means = [summ[(summ.classifier == c) & (summ.condition == cond)][f"{metric}_mean"].values[0]
                     for c in clf_names]
            stds = [summ[(summ.classifier == c) & (summ.condition == cond)][f"{metric}_std"].values[0]
                    for c in clf_names]
            lab = "no-aug" if cond == "none" else NICE.get(cond, cond)
            ax.bar(x + i * w, means, w, yerr=stds, capsize=2,
                   color=MODEL_C.get(cond, "k"), alpha=.85, label=lab)
        ax.axhline(0.5, color="k", ls="--", lw=1)
        ax.set_xticks(x + w * (len(conditions) - 1) / 2); ax.set_xticklabels(clf_names)
        ax.set_ylabel(metric.upper()); ax.set_title(metric.upper()); ax.legend(fontsize=8)
    fig.suptitle(f"Cross-study (LODO) {args.disease} prediction — augmentation utility "
                 f"(β={args.beta}, {len(studies)} studies)", y=1.02, fontsize=13)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "crossstudy.png", dpi=130, bbox_inches="tight")
    print(f"\n[crossstudy] wrote crossstudy_raw.csv, crossstudy_summary.csv, "
          f"crossstudy.png to {out}")


if __name__ == "__main__":
    main()

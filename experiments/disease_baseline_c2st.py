#!/usr/bin/env python
"""
disease_baseline_c2st.py — two diagnostics on disease-stratified generation:

  (1) UNCONDITIONAL-PRIOR BASELINE.  This checkpoint IS disease-conditioned
      (MrVI-style u->z FiLM, n_labels = #unique `disease` strings), so disease
      enters generation two ways:
        * VAMP   — seed z from the encoder posterior of the cell's REAL samples
                   (disease-aware through u), decode on the cell's study batch.
        * PRIOR  — z ~ N(0, I) with NO label conditioning (label_id=None),
                   decode on the study batch only.  This is the "ignore disease"
                   baseline: how well does study-batch-only generation match a
                   specific disease cell?
  (2) C2ST (classifier two-sample test).  Per (disease, study) cell, train a
      logistic-regression classifier (CLR features, 5-fold stratified CV) to tell
      REAL from GENERATED.  AUC ~ 0.5 = indistinguishable (good); ~1.0 = the
      generator is easily caught.  Reported for both VAMP and PRIOR generation.

Disease membership is by INCLUSION on tokens of the `disease` column (split ';').

Outputs to <run>/disease_baseline_c2st/:
  <disease>.png              C2ST-AUC and Bray-Curtis bars, VAMP vs PRIOR, per study
  disease_baseline_c2st.csv  per (disease, study) metrics
  disease_baseline_summary.csv  per-disease pooled means

Usage:
    python experiments/disease_baseline_c2st.py --run outputs/treevae/default
    python experiments/disease_baseline_c2st.py --run outputs/treevae/default \
        --diseases IBD,T2D,CRC --min-cell 30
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
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
except Exception:                                            # pragma: no cover
    LogisticRegression = None

REAL_C, VAMP_C, PRIOR_C = "#3b75af", "#ef8636", "#519e3e"    # real / vamp / prior


def alpha_diversity(counts):
    c = counts.astype(float)
    tot = c.sum(1, keepdims=True)
    p = np.divide(c, tot, out=np.zeros_like(c), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(p), 0.0)
    return (c > 0).sum(1), -(p * logp).sum(1)


def bray_mean(A, B, block=128):
    """Mean Bray-Curtis between rows of A and rows of B (chunked, memory-safe)."""
    A = np.asarray(A, np.float32); B = np.asarray(B, np.float32)
    sa = A.sum(1); sb = B.sum(1)
    tot = 0.0; n = 0
    for i in range(0, len(A), block):
        sl = slice(i, min(i + block, len(A)))
        num = np.abs(A[sl, None, :] - B[None, :, :]).sum(-1)
        den = sa[sl, None] + sb[None, :] + 1e-12
        d = num / den
        tot += d.sum(); n += d.size
    return tot / max(n, 1)


def clr(P, eps=1e-6):
    """Centered log-ratio with pseudocount (rows = samples)."""
    L = np.log(np.asarray(P, np.float64) + eps)
    return L - L.mean(1, keepdims=True)


def c2st_auc(real_P, gen_P, seed=0):
    """5-fold CV ROC-AUC distinguishing real (0) from generated (1). 0.5 = ideal."""
    if LogisticRegression is None or len(real_P) < 10 or len(gen_P) < 10:
        return float("nan")
    X = clr(np.vstack([real_P, gen_P]))
    y = np.concatenate([np.zeros(len(real_P)), np.ones(len(gen_P))]).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", default=None,
                    help="output dir (default <run>/disease_baseline_c2st)")
    ap.add_argument("--diseases", default=None,
                    help="comma-separated disease tokens; default = auto top tokens")
    ap.add_argument("--min-cell", type=int, default=30,
                    help="min real samples of a disease within a study to evaluate it")
    ap.add_argument("--max-diseases", type=int, default=10)
    ap.add_argument("--min-total", type=int, default=120)
    ap.add_argument("--cap", type=int, default=400,
                    help="cap samples per cell (per side) for O(n^2) / C2ST")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    log, logfile = setup_logging("disease_baseline_c2st")
    log_context(log, args=vars(args))
    ckpt = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
    bundle = load_bundle(ckpt["config"], ROOT)
    model = build_model(ckpt, bundle, device="cpu")
    log.info(f"run: {run}  batch_mode: {ckpt['config'].get('batch_mode','fixed')}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    md = bundle["metadata"].reset_index(drop=True).copy()
    counts_t = bundle["dataset"].counts
    props = bundle["dataset"].props.numpy()
    b_n = bundle["b_n"]
    study = md["study_name"].values
    disease_raw = md["disease"].fillna("").values
    study_to_b = md.groupby("study_name")["batch_idx"].first().to_dict()

    tokens = md["disease"].fillna("").str.split(";")
    flat = pd.Series([t for row in tokens for t in row if t and t != "healthy"])
    tok_counts = flat.value_counts()
    if args.diseases:
        disease_list = [d.strip() for d in args.diseases.split(",")]
    else:
        disease_list = tok_counts[tok_counts >= args.min_total].index.tolist()[:args.max_diseases]
    print(f"diseases evaluated: {disease_list}")
    if LogisticRegression is None:
        print("WARNING: sklearn unavailable — C2ST AUC will be NaN")

    out = Path(args.out_dir) if args.out_dir else run / "disease_baseline_c2st"
    out.mkdir(parents=True, exist_ok=True)

    cell_rows, summ_rows = [], []

    for disease in disease_list:
        pos = np.array([disease in d.split(";") for d in disease_raw])
        studies = [s for s in sorted(set(study[pos]))
                   if (pos & (study == s)).sum() >= args.min_cell]
        if not studies:
            print(f"  [{disease}] no study with >= {args.min_cell} samples — skipped")
            continue
        print(f"  [{disease}] {pos.sum()} samples; {len(studies)} qualifying studies")

        per_study = []
        for s in studies:
            idx = np.where(pos & (study == s))[0]
            bidx = int(study_to_b[s])
            real_counts = counts_t[idx]
            real_props = props[idx]
            n_gen = len(idx)

            # disease-aware generation (VAMP): seed u from this cell's real samples
            v_props, v_counts = model.generate(
                batch_id=bidx, n=n_gen, mode="vamp",
                vamp_counts=real_counts, vamp_b=b_n[idx],
                return_counts=True, re_mode="mean")
            v_props = v_props.numpy(); v_counts = v_counts.numpy()
            # baseline: unconditional prior, study batch only (ignore disease)
            p_props, p_counts = model.generate(
                batch_id=bidx, n=n_gen, mode="prior", label_id=None,
                return_counts=True, re_mode="mean")
            p_props = p_props.numpy(); p_counts = p_counts.numpy()

            r_rich, r_sh = alpha_diversity(real_counts.numpy())
            v_rich, v_sh = alpha_diversity(v_counts)
            p_rich, p_sh = alpha_diversity(p_counts)

            # cap for O(n^2) beta + C2ST
            ci = (rng.choice(len(idx), args.cap, replace=False)
                  if len(idx) > args.cap else np.arange(len(idx)))
            rr = bray_mean(real_props[ci], real_props[ci])
            rv = bray_mean(real_props[ci], v_props[ci])
            rp = bray_mean(real_props[ci], p_props[ci])

            auc_v = c2st_auc(real_props[ci], v_props[ci], seed=args.seed)
            auc_p = c2st_auc(real_props[ci], p_props[ci], seed=args.seed)

            cell_rows.append(dict(
                disease=disease, study=s, n=len(idx),
                rich_real=r_rich.mean(), rich_vamp=v_rich.mean(), rich_prior=p_rich.mean(),
                shannon_real=r_sh.mean(), shannon_vamp=v_sh.mean(), shannon_prior=p_sh.mean(),
                bray_real_real=rr, bray_real_vamp=rv, bray_real_prior=rp,
                c2st_vamp=auc_v, c2st_prior=auc_p))
            per_study.append(dict(study=s, rr=rr, rv=rv, rp=rp,
                                  auc_v=auc_v, auc_p=auc_p))

        df = pd.DataFrame(per_study)
        summ_rows.append(dict(
            disease=disease, n_studies=len(studies),
            bray_real_real=df.rr.mean(), bray_real_vamp=df.rv.mean(),
            bray_real_prior=df.rp.mean(),
            c2st_vamp=df.auc_v.mean(), c2st_prior=df.auc_p.mean()))

        # ── figure: C2ST AUC + Bray-Curtis, VAMP vs PRIOR, per study ──────────
        labs = [d["study"].replace("_", "\n") for d in per_study]
        x = np.arange(len(per_study))
        fig, axs = plt.subplots(1, 2, figsize=(max(8, 1.6 * len(x) + 4), 5))

        ax = axs[0]
        ax.bar(x - .2, df.auc_v, .4, color=VAMP_C, label="VAMP (disease-aware)")
        ax.bar(x + .2, df.auc_p, .4, color=PRIOR_C, label="prior (batch only)")
        ax.axhline(0.5, color="k", ls="--", lw=.8)
        ax.set_ylim(0.45, 1.02)
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7)
        ax.set_ylabel("C2ST ROC-AUC  (0.5 = indistinguishable)")
        ax.set_title("real-vs-generated distinguishability", fontsize=10)
        ax.legend(fontsize=8)

        ax = axs[1]
        ax.bar(x - .27, df.rr, .27, color=REAL_C, label="real-real")
        ax.bar(x, df.rv, .27, color=VAMP_C, label="real-VAMP")
        ax.bar(x + .27, df.rp, .27, color=PRIOR_C, label="real-prior")
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7)
        ax.set_ylabel("mean Bray-Curtis")
        ax.set_title("beta: within-real vs real-vs-gen", fontsize=10)
        ax.legend(fontsize=8)

        fig.suptitle(f"{disease} — disease-aware (VAMP) vs unconditional-prior baseline "
                     f"({len(studies)} studies)", fontsize=12)
        fig.tight_layout()
        safe = disease.replace("/", "_").replace(" ", "_")
        stamp_fig(fig); fig.savefig(out / f"{safe}.png", dpi=120); plt.close(fig)

    cells = pd.DataFrame(cell_rows)
    stamp_df(cells).to_csv(out / "disease_baseline_c2st.csv", index=False)
    summ = pd.DataFrame(summ_rows)
    stamp_df(summ).to_csv(out / "disease_baseline_summary.csv", index=False)

    print("\n=== per (disease, study) ===")
    print(cells.to_string(index=False))
    print("\n=== pooled per disease ===")
    print(summ.to_string(index=False))
    print(f"\nwrote figures + csvs to {out}")


if __name__ == "__main__":
    main()

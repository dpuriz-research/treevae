#!/usr/bin/env python
"""
ibd_eval.py — IBD vs non-IBD evaluation, restricted to studies that contain IBD.

Cohort: only the study batches in which AT LEAST ONE sample is IBD.  Membership
in the IBD class is tested by INCLUSION (`disease`.str.contains("IBD")), not
equality, so combination labels like "IBD;perianal_fistula" still count as IBD.

Two analyses (run on the same cohort):

  1. Real-data EDA — the actual samples (no model):
       * alpha diversity (richness / Shannon), IBD vs non-IBD, pooled + per-study
       * Bray-Curtis PCoA coloured by disease group
       * differential taxa (Mann-Whitney U on proportions), pooled + within-study

  2. Model latent-u separation — uses the trained random-effect model:
       * encode every sample to its DEBATCHED posterior-mean latent u
       * PCoA(u) coloured by IBD vs non-IBD and by study
       * IBD silhouette + 5-fold logistic-regression AUC predicting IBD from u
         (pooled and within-study), vs the STUDY silhouette in the same space
         (does the batch-corrected representation keep disease biology while
         mixing studies?)

Outputs to <run>/ibd_eval/:
  ibd_alpha.png, ibd_beta.png, ibd_latent.png
  ibd_alpha.csv, ibd_diff_taxa.csv, ibd_latent_scores.csv, ibd_cohort.csv

Usage:
    python experiments/ibd_eval.py --run outputs/treevae/default
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, silhouette_score
except Exception:                                            # pragma: no cover
    LogisticRegression = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from treevae import load_bundle                              # noqa: E402
from treevae.loader import build_model                       # noqa: E402
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402

IBD_C, NON_C = "#d1495b", "#3b75af"                          # IBD=red, non-IBD=blue


# ── small helpers (mirrors evaluate_treevae.py) ───────────────────────────────
def alpha_diversity(counts):
    c = counts.astype(float)
    tot = c.sum(1, keepdims=True)
    p = np.divide(c, tot, out=np.zeros_like(c), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(p), 0.0)
    richness = (c > 0).sum(1)
    shannon = -(p * logp).sum(1)
    return pd.DataFrame(dict(richness=richness, shannon=shannon))


def bray_curtis_matrix(P, block=256):
    """Row-chunked Bray-Curtis so we never materialise an (N, N, K) tensor."""
    P = np.asarray(P, dtype=np.float32)
    n = P.shape[0]
    rowsum = P.sum(1)
    D = np.empty((n, n), dtype=np.float32)
    for i in range(0, n, block):
        sl = slice(i, min(i + block, n))
        num = np.abs(P[sl, None, :] - P[None, :, :]).sum(-1)        # (b, n)
        den = (rowsum[sl, None] + rowsum[None, :]) + 1e-12
        D[sl] = num / den
    return D


def pcoa(dist, k=2):
    n = dist.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (dist ** 2) @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]
    return V[:, idx] * np.sqrt(np.clip(w[idx], 0, None))


def logit_auc(X, y, seed=0):
    """5-fold stratified CV AUC for predicting y (binary) from features X."""
    if LogisticRegression is None or len(np.unique(y)) < 2 or y.sum() < 5 or (~y).sum() < 5:
        return float("nan")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


def sil(X, labels):
    if silhouette_score is None or len(set(labels)) < 2:
        return float("nan")
    return float(silhouette_score(X, np.asarray(labels)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir with best_model.pt + config")
    ap.add_argument("--out-dir", default=None, help="output dir (default <run>/ibd_eval)")
    ap.add_argument("--cap", type=int, default=2500,
                    help="max samples for O(n^2) Bray-Curtis/PCoA (subsampled, stratified)")
    ap.add_argument("--top-taxa", type=int, default=25, help="differential taxa to report")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    log, logfile = setup_logging("ibd_eval")
    log_context(log, args=vars(args))
    ckpt = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
    bundle = load_bundle(ckpt["config"], ROOT)
    model = build_model(ckpt, bundle, device="cpu")

    md = bundle["metadata"].reset_index(drop=False).copy()    # row-aligned with dataset
    counts = bundle["dataset"].counts.numpy()
    props = bundle["dataset"].props.numpy()
    b_n = bundle["b_n"]
    taxa = [t.replace("species:", "") for t in bundle["taxa"]]
    N = len(md)
    assert len(counts) == N, "metadata / counts misaligned"

    # ── cohort: studies that contain >=1 IBD sample (INCLUSION, not equality) ──
    is_ibd = md["disease"].fillna("").str.contains("IBD").values
    ibd_studies = sorted(md.loc[is_ibd, "study_name"].unique().tolist())
    in_cohort = md["study_name"].isin(ibd_studies).values

    out = Path(args.out_dir) if args.out_dir else run / "ibd_eval"
    out.mkdir(parents=True, exist_ok=True)

    coh = md.loc[in_cohort, ["study_name", "disease"]].copy()
    coh["is_ibd"] = is_ibd[in_cohort]
    cohort_tbl = (coh.groupby("study_name")["is_ibd"]
                  .agg(ibd="sum", total="count")
                  .assign(non_ibd=lambda d: d.total - d.ibd))
    stamp_df(cohort_tbl).to_csv(out / "ibd_cohort.csv")
    print(f"\nIBD-containing studies ({len(ibd_studies)}); IBD by inclusion match "
          f"on `disease`.contains('IBD'):")
    print(cohort_tbl)
    print(f"\ncohort N={in_cohort.sum()}  IBD={is_ibd[in_cohort].sum()}  "
          f"non-IBD={(in_cohort & ~is_ibd).sum()}")

    # restrict everything to cohort
    idx = np.where(in_cohort)[0]
    md_c = md.iloc[idx].reset_index(drop=True)
    counts_c = counts[idx]
    props_c = props[idx]
    y = is_ibd[idx]
    study_c = md_c["study_name"].values

    # ════════════════════════════ 1. REAL-DATA EDA ═══════════════════════════
    alpha = alpha_diversity(counts_c)
    alpha["is_ibd"] = y
    alpha["study"] = study_c
    alpha_summary = (alpha.groupby("is_ibd")[["richness", "shannon"]]
                     .agg(["mean", "median", "std", "count"]))
    stamp_df(alpha).to_csv(out / "ibd_alpha.csv", index=False)

    # alpha figure: pooled box + per-study Shannon
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, met in zip(axes[:2], ["richness", "shannon"]):
        data = [alpha.loc[~y, met], alpha.loc[y, met]]
        bp = ax.boxplot(data, labels=["non-IBD", "IBD"], patch_artist=True, widths=.6)
        for patch, c in zip(bp["boxes"], [NON_C, IBD_C]):
            patch.set_facecolor(c); patch.set_alpha(.6)
        u, p = mannwhitneyu(data[1], data[0], alternative="two-sided")
        ax.set_title(f"{met} (pooled)\nMann-Whitney p={p:.1e}", fontsize=10)
    # per-study Shannon (only studies with both classes)
    ax = axes[2]
    studies_both = [s for s in ibd_studies
                    if alpha.loc[study_c == s, "is_ibd"].nunique() == 2]
    positions, ticklab = [], []
    for i, s in enumerate(studies_both):
        m = study_c == s
        d0 = alpha.loc[m & ~y, "shannon"]; d1 = alpha.loc[m & y, "shannon"]
        bp = ax.boxplot([d0, d1], positions=[i * 3, i * 3 + 1], widths=.8,
                        patch_artist=True)
        for patch, c in zip(bp["boxes"], [NON_C, IBD_C]):
            patch.set_facecolor(c); patch.set_alpha(.6)
        positions.append(i * 3 + .5); ticklab.append(s.replace("_", "\n"))
    ax.set_xticks(positions); ax.set_xticklabels(ticklab, fontsize=7)
    ax.set_title("Shannon by study (blue=non-IBD, red=IBD)", fontsize=10)
    fig.suptitle("IBD vs non-IBD — alpha diversity", fontsize=12)
    fig.tight_layout()
    stamp_fig(fig); fig.savefig(out / "ibd_alpha.png", dpi=120); plt.close(fig)

    # Bray-Curtis PCoA on real proportions (stratified subsample for O(n^2))
    rng = np.random.default_rng(args.seed)
    if len(idx) > args.cap:
        sub = rng.choice(len(idx), size=args.cap, replace=False)
    else:
        sub = np.arange(len(idx))
    D = bray_curtis_matrix(props_c[sub])
    co = pcoa(D)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    ys = y[sub]
    axs[0].scatter(co[~ys, 0], co[~ys, 1], s=8, alpha=.5, color=NON_C, label="non-IBD")
    axs[0].scatter(co[ys, 0], co[ys, 1], s=8, alpha=.5, color=IBD_C, label="IBD")
    axs[0].legend(fontsize=8); axs[0].set_title("Bray-Curtis PCoA — by disease")
    axs[0].set_xticks([]); axs[0].set_yticks([])
    cmap = plt.get_cmap("tab10")
    for i, s in enumerate(ibd_studies):
        m = study_c[sub] == s
        axs[1].scatter(co[m, 0], co[m, 1], s=8, alpha=.5, color=cmap(i % 10),
                       label=s[:14])
    axs[1].legend(fontsize=6); axs[1].set_title("Bray-Curtis PCoA — by study")
    axs[1].set_xticks([]); axs[1].set_yticks([])
    bc_sil_disease = sil(co, ys); bc_sil_study = sil(co, study_c[sub])
    fig.suptitle(f"Real composition  |  disease silhouette={bc_sil_disease:.3f}  "
                 f"study silhouette={bc_sil_study:.3f}", fontsize=11)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "ibd_beta.png", dpi=120); plt.close(fig)

    # differential taxa (Mann-Whitney on proportions): pooled + within-study mean
    rows = []
    for j, t in enumerate(taxa):
        a = props_c[y, j]; b = props_c[~y, j]
        try:
            u, p = mannwhitneyu(a, b, alternative="two-sided")
        except ValueError:
            p = np.nan
        # within-study log2 fold change of mean prevalence-weighted abundance, averaged
        lfcs = []
        for s in studies_both:
            m = study_c == s
            ma = props_c[m & y, j].mean(); mb = props_c[m & ~y, j].mean()
            if ma > 0 and mb > 0:
                lfcs.append(np.log2(ma / mb))
        rows.append(dict(
            taxon=t,
            mean_ibd=a.mean(), mean_non=b.mean(),
            prev_ibd=(a > 0).mean(), prev_non=(b > 0).mean(),
            log2fc_pooled=np.log2((a.mean() + 1e-9) / (b.mean() + 1e-9)),
            log2fc_within_study=np.nanmean(lfcs) if lfcs else np.nan,
            mwu_p=p))
    diff = pd.DataFrame(rows)
    diff["abs_lfc"] = diff["log2fc_pooled"].abs()
    diff = diff.sort_values("mwu_p").reset_index(drop=True)
    stamp_df(diff).to_csv(out / "ibd_diff_taxa.csv", index=False)

    # ═══════════════════════════ 2. LATENT-u SEPARATION ══════════════════════
    with torch.no_grad():
        u = model.encode_u(bundle["dataset"].counts[idx],
                           b_n[idx]).cpu().numpy()            # debatched posterior mean

    # PCoA(u) via euclidean distance (consistent w/ ordination style)
    if len(idx) > args.cap:
        usub = sub
    else:
        usub = np.arange(len(idx))
    from scipy.spatial.distance import squareform, pdist
    Du = squareform(pdist(u[usub]))
    cou = pcoa(Du)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    ys = y[usub]
    axs[0].scatter(cou[~ys, 0], cou[~ys, 1], s=8, alpha=.5, color=NON_C, label="non-IBD")
    axs[0].scatter(cou[ys, 0], cou[ys, 1], s=8, alpha=.5, color=IBD_C, label="IBD")
    axs[0].legend(fontsize=8); axs[0].set_title("Latent u (debatched) — by disease")
    axs[0].set_xticks([]); axs[0].set_yticks([])
    for i, s in enumerate(ibd_studies):
        m = study_c[usub] == s
        axs[1].scatter(cou[m, 0], cou[m, 1], s=8, alpha=.5, color=cmap(i % 10),
                       label=s[:14])
    axs[1].legend(fontsize=6); axs[1].set_title("Latent u (debatched) — by study")
    axs[1].set_xticks([]); axs[1].set_yticks([])
    u_sil_disease = sil(cou, ys); u_sil_study = sil(cou, study_c[usub])
    fig.suptitle(f"Debatched latent u  |  disease silhouette={u_sil_disease:.3f}  "
                 f"study silhouette={u_sil_study:.3f} (low=studies mixed)", fontsize=11)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "ibd_latent.png", dpi=120); plt.close(fig)

    # AUC predicting IBD from u: pooled + within-study
    auc_pooled = logit_auc(u, y, seed=args.seed)
    score_rows = [dict(scope="pooled", n=len(y), n_ibd=int(y.sum()),
                       auc_u=auc_pooled,
                       sil_disease_u=u_sil_disease, sil_study_u=u_sil_study,
                       sil_disease_bray=bc_sil_disease, sil_study_bray=bc_sil_study)]
    for s in studies_both:
        m = study_c == s
        score_rows.append(dict(scope=s, n=int(m.sum()), n_ibd=int(y[m].sum()),
                               auc_u=logit_auc(u[m], y[m], seed=args.seed),
                               sil_disease_u=sil(u[m], y[m]),
                               sil_study_u=np.nan, sil_disease_bray=np.nan,
                               sil_study_bray=np.nan))
    scores = pd.DataFrame(score_rows)
    stamp_df(scores).to_csv(out / "ibd_latent_scores.csv", index=False)

    # ── summary ───────────────────────────────────────────────────────────────
    print("\n=== alpha diversity (pooled) ===")
    print(alpha_summary)
    print("\n=== top differential taxa (by Mann-Whitney p) ===")
    print(diff.head(args.top_taxa)[
        ["taxon", "mean_ibd", "mean_non", "prev_ibd", "prev_non",
         "log2fc_pooled", "log2fc_within_study", "mwu_p"]].to_string(index=False))
    print("\n=== latent-u separation ===")
    print(scores.to_string(index=False))
    print(f"\nReal Bray-Curtis: disease silhouette={bc_sil_disease:.3f}, "
          f"study silhouette={bc_sil_study:.3f}")
    print(f"Debatched u    : disease silhouette={u_sil_disease:.3f}, "
          f"study silhouette={u_sil_study:.3f}  "
          f"(lower study sil ⇒ batch correction working)")
    print(f"\nwrote figures + csvs to {out}")


if __name__ == "__main__":
    main()

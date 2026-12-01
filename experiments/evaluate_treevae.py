#!/usr/bin/env python
"""
evaluate_treevae.py — Per-batch alpha/beta diversity EDA, generated vs real.

The model is batch-conditional, so we compare, FOR EACH study batch, the real
samples of that batch against samples generated conditioned on that same batch.

Diversity is computed on Multinomial counts at the model's depth (both real and
generated), so the two are directly comparable — the inverse tree-ratio transform
alone yields strictly-positive proportions, which would make richness trivially K.

Outputs to <run>/evaluation/:
  alpha_by_batch.png   — richness / Shannon / Simpson / Pielou, real vs gen,
                         one box-pair per batch (x-axis = study)
  beta_by_batch.png    — one PCoA (Bray–Curtis) panel per batch, real vs gen
  beta_summary.png     — per-batch mean Bray–Curtis: real–real vs real–gen
  alpha_by_batch.csv, beta_by_batch.csv

Usage:
    python experiments/evaluate_treevae.py --run outputs/treevae/default
    python experiments/evaluate_treevae.py --run outputs/treevae/default \
        --top-batches 8 --cap 300 --mode vamp
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
try:
    from sklearn.metrics import silhouette_score
except Exception:
    silhouette_score = None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import load_bundle, build_model   # noqa: E402
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df   # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

REAL_C, GEN_C = "#3b75af", "#ef8636"   # real=blue, generated=orange


# ── diversity metrics (on count matrices) ─────────────────────────────────────
def alpha_diversity(counts: np.ndarray) -> pd.DataFrame:
    """Per-sample richness, Shannon H, Simpson (1−Σp²), Pielou evenness."""
    c = counts.astype(float)
    tot = c.sum(1, keepdims=True)
    p = np.divide(c, tot, out=np.zeros_like(c), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(p), 0.0)
    richness = (c > 0).sum(1)
    shannon  = -(p * logp).sum(1)
    simpson  = 1.0 - (p ** 2).sum(1)
    pielou   = np.divide(shannon, np.log(richness),
                         out=np.zeros_like(shannon), where=richness > 1)
    return pd.DataFrame(dict(richness=richness, shannon=shannon,
                             simpson=simpson, pielou=pielou))


def bray_curtis_matrix(P: np.ndarray) -> np.ndarray:
    num = np.abs(P[:, None] - P[None]).sum(-1)
    den = (P[:, None] + P[None]).sum(-1) + 1e-12
    return num / den


def pcoa(dist: np.ndarray, k: int = 2) -> np.ndarray:
    n = dist.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (dist ** 2) @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:k]
    return V[:, idx] * np.sqrt(np.clip(w[idx], 0, None))


def clr(P, eps=1e-6):
    P = np.clip(P, eps, None)
    L = np.log(P)
    return L - L.mean(1, keepdims=True)


def pca2(X):
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T


def _scatter_cat(ax, co, labels, title, max_cats=10):
    labels = np.asarray([str(x) for x in labels])
    cats = pd.Series(labels).value_counts().index.tolist()
    if len(cats) > max_cats:
        keep = set(cats[:max_cats])
        labels = np.array([x if x in keep else "other" for x in labels])
        cats = cats[:max_cats] + ["other"]
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(cats):
        msk = labels == c
        ax.scatter(co[msk, 0], co[msk, 1], s=8, alpha=.55, color=cmap(i % 10),
                   label=str(c)[:16])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6, markerscale=1.6, loc="best")


def _sil(X, labels):
    """Batch silhouette (lower ⇒ batches more mixed). None if unavailable."""
    if silhouette_score is None or len(set(labels)) < 2:
        return float("nan")
    return float(silhouette_score(X, labels))


def debatched_section(model, bundle, out_dir, batches, cap, rng, device):
    """Debatched evaluation for random_effect models: both views.

    (1) Beta on compositions — PCoA(Bray–Curtis) of real vs DEBATCHED (r_b=0)
        reconstructions, coloured by batch (batches should mix when debatched).
    (2) u-latent ordination — PCA of the batch-free latent u, by batch & disease.
    (3) Alpha diversity per batch on the debatched compositions.
    Batch silhouettes quantify mixing (lower = more mixed).
    """
    counts_all = bundle["dataset"].counts
    b_all      = bundle["b_n"].numpy()
    md         = bundle["metadata"]
    idx2study  = (md.groupby("batch_idx")["batch_label"].first().to_dict()
                  if "batch_label" in md.columns else {})
    disease    = (md["sample_label"].astype(str).values
                  if "sample_label" in md.columns else None)

    # stratified subsample across the chosen batches
    sel = []
    for bid in batches:
        ii = np.where(b_all == bid)[0]
        if len(ii) > cap:
            ii = rng.choice(ii, cap, replace=False)
        sel.append(ii)
    sel       = np.concatenate(sel)
    counts    = counts_all[sel]
    bt        = torch.as_tensor(b_all[sel], dtype=torch.long, device=device)
    study_lab = np.array([str(idx2study.get(int(x), x)) for x in b_all[sel]])
    dis_lab   = disease[sel] if disease is not None else None

    # u is the BATCH-CORRECTED latent (the encoder is FiLM'd on the batch, the
    # decoder never sees it), so decoding u directly — cov_free=True, i.e.
    # skipping the u->z covariate residual — is an EXACT batch-free
    # reconstruction, not the approximate post-hoc subtraction the retired
    # random-effect path performed.
    u                  = model.encode_u(counts.to(device), bt).cpu().numpy()
    deb_props, deb_cnt = model.reconstruct(counts.to(device), bt, cov_free=True,
                                           return_counts=True)
    deb_props, deb_cnt = deb_props.cpu().numpy(), deb_cnt.cpu().numpy()
    real_props         = (counts / counts.sum(1, keepdim=True)).numpy()

    # cap for O(n²) distance / silhouette work
    m  = min(1500, len(sel))
    ci = rng.choice(len(sel), m, replace=False)
    sil_real = _sil(clr(real_props[ci]), study_lab[ci])
    sil_deb  = _sil(clr(deb_props[ci]),  study_lab[ci])
    sil_u    = _sil(u[ci],               study_lab[ci])

    # View 1: beta on compositions
    cor = pcoa(bray_curtis_matrix(real_props[ci]))
    cod = pcoa(bray_curtis_matrix(deb_props[ci]))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
    _scatter_cat(ax[0], cor, study_lab[ci],
                 f"real compositions — by batch\nbatch silhouette={sil_real:.3f}")
    _scatter_cat(ax[1], cod, study_lab[ci],
                 f"BATCH-FREE (decode u) — by batch\nbatch silhouette={sil_deb:.3f} (lower=mixed)")
    fig.suptitle("Beta diversity (Bray–Curtis PCoA): does the batch-free space remove batch separation?",
                 y=1.02, fontsize=13)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "debatched_beta_compositions.png",
                                    dpi=130, bbox_inches="tight")

    # View 2: u-latent ordination
    co_u = pca2(u[ci])
    npan = 2 if dis_lab is not None else 1
    fig, ax = plt.subplots(1, npan, figsize=(6.5 * npan, 5.6), squeeze=False)
    ax = ax[0]
    _scatter_cat(ax[0], co_u, study_lab[ci],
                 f"u latent — by batch\nbatch silhouette={sil_u:.3f} (lower=mixed)")
    if dis_lab is not None:
        _scatter_cat(ax[1], co_u, dis_lab[ci], "u latent — by disease (biology retained?)")
    fig.suptitle("Debatched latent u (PCA)", y=1.02, fontsize=13)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "debatched_u_latent.png",
                                    dpi=130, bbox_inches="tight")

    # View 3: alpha diversity per batch on debatched compositions
    a = alpha_diversity(deb_cnt); a["batch"] = study_lab
    fig, axes = plt.subplots(1, 2, figsize=(max(10, 1.3 * len(batches)), 4.5))
    for axx, mtr in zip(axes, ["richness", "shannon"]):
        labs = [str(idx2study.get(int(b), b)) for b in batches]
        data = [a.loc[a.batch == lb, mtr].values for lb in labs]
        bp = axx.boxplot(data, showfliers=False, patch_artist=True)
        for box in bp["boxes"]:
            box.set_facecolor(GEN_C); box.set_alpha(.65)
        for med in bp["medians"]:
            med.set_color("black")
        axx.set_xticks(range(1, len(labs) + 1))
        axx.set_xticklabels([s[:14] for s in labs], rotation=40, ha="right", fontsize=8)
        axx.set_ylabel(mtr); axx.set_title(f"debatched {mtr} by batch")
    fig.suptitle("Alpha diversity of debatched compositions (per batch)", y=1.02, fontsize=13)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "debatched_alpha_by_batch.png",
                                    dpi=130, bbox_inches="tight")

    print("\n=== debatched mixing (batch silhouette, lower ⇒ batches mixed) ===")
    print(f"  real compositions (CLR):     {sil_real:.3f}")
    print(f"  debatched compositions (CLR):{sil_deb:.3f}")
    print(f"  u latent:                    {sil_u:.3f}")
    print(f"[treevae] wrote debatched_beta_compositions.png, debatched_u_latent.png, "
          f"debatched_alpha_by_batch.png to {out_dir}")


def _per_batch_value(md, col, nb):
    """Most common (modal) value of a metadata column per batch, as strings."""
    out = {}
    for idx, s in md.groupby("batch_idx")[col]:
        s = s.dropna().astype(str)
        out[idx] = s.mode().iloc[0] if len(s) else "unknown"
    return np.array([str(out.get(i, "unknown")) for i in range(nb)])


def plot_batch_effects(model, bundle, out_dir, color_by):
    """Cluster studies by their LATENT BATCH SIGNATURE — the mean u→z residual
    eps each batch induces (model.covariate_effect_matrix), which replaced the
    retired per-batch random-effect posterior means.

    Grid of PCA scatters (same coords), one panel per metadata covariate, so you
    can see which axis the study clustering tracks; plus a Ward dendrogram.
    Points = studies, size ∝ #samples.
    """
    from scipy.cluster.hierarchy import linkage, dendrogram
    from treevae.model import covariate_effect_matrix

    eff = covariate_effect_matrix(model)
    if eff is None:
        print("[treevae] (skipping batch-effect clustering — unconditional model)")
        return
    re_mean = eff.numpy()                                    # (n_levels, d)
    tau     = float(np.linalg.norm(re_mean, axis=1).mean())
    nb      = re_mean.shape[0]
    md      = bundle["metadata"]
    idx2study = md.groupby("batch_idx")["batch_label"].first().to_dict()
    n_per     = md.groupby("batch_idx").size().to_dict()
    studies   = [str(idx2study.get(i, f"batch{i}")) for i in range(nb)]
    sizes     = np.array([n_per.get(i, 1) for i in range(nb)], dtype=float)
    sizes_pt  = 40 + 220 * sizes / sizes.max()
    norms     = np.linalg.norm(re_mean, axis=1)
    co        = pca2(re_mean)

    stamp_df(pd.DataFrame(re_mean, index=studies,
                 columns=[f"re{j}" for j in range(re_mean.shape[1])])).to_csv(
        out_dir / "batch_effects_means.csv")

    # keep covariates that exist and have ≥2 distinct values across studies
    cands = [c.strip() for c in color_by.split(",") if c.strip()]
    covs  = []
    for c in cands:
        if c in md.columns:
            vals = _per_batch_value(md, c, nb)
            if len(set(vals)) >= 2:
                covs.append((c, vals))
    if not covs:
        covs = [("study", np.array(studies))]

    def _panel(ax, labels, title):
        cats = pd.Series(labels).value_counts().index.tolist()
        if len(cats) > 10:
            keep = set(cats[:10])
            labels = np.array([x if x in keep else "other" for x in labels])
            cats = cats[:10] + ["other"]
        cmap = plt.get_cmap("tab10")
        for i, c in enumerate(cats):
            m = labels == c
            ax.scatter(co[m, 0], co[m, 1], s=sizes_pt[m], color=cmap(i % 10),
                       alpha=.75, edgecolor="k", linewidth=.3, label=str(c)[:16])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)
        ax.legend(fontsize=6, markerscale=1.2, loc="best")

    # ── grid of covariate-coloured PCA panels ──────────────────────────────────
    ncol = min(3, len(covs)); nrow = int(np.ceil(len(covs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 5 * nrow), squeeze=False)
    for ax, (name, vals) in zip(axes.ravel(), covs):
        _panel(ax, vals, f"by {name}")
    for ax in axes.ravel()[len(covs):]:
        ax.axis("off")
    fig.suptitle(f"Batch random-effect posterior means r_b (PCA of {re_mean.shape[1]}D); "
                 f"point size ∝ #samples; mean ‖eps_b‖≈{tau:.2f}", y=1.0, fontsize=12)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "batch_effects_pca.png", dpi=140, bbox_inches="tight")

    # ── Ward dendrogram (study names) ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, max(6, 0.16 * nb)))
    Z = linkage(re_mean, method="ward")
    dendrogram(Z, labels=studies, ax=ax, orientation="right", leaf_font_size=6)
    ax.set_title("Hierarchical clustering of studies (Ward on r_b posterior means)")
    ax.set_xlabel("distance")
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "batch_effects_dendrogram.png", dpi=140,
                                    bbox_inches="tight")

    print(f"\n[treevae] batch effects: {nb} studies × {re_mean.shape[1]} dims; "
          f"mean ‖eps_b‖≈{tau:.3f}; range [{norms.min():.2f}, {norms.max():.2f}]")
    print(f"[treevae] coloured PCA by: {', '.join(n for n, _ in covs)}")
    print(f"[treevae] wrote batch_effects_pca.png, batch_effects_dendrogram.png, "
          f"batch_effects_means.csv to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training run dir (has best_model.pt)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--top-batches", type=int, default=8,
                    help="number of largest study batches to evaluate")
    ap.add_argument("--all-batches", action="store_true",
                    help="evaluate every retained study batch; overrides --top-batches")
    ap.add_argument("--studies", default=None,
                    help="comma-separated study_name list to evaluate (overrides --top-batches)")
    ap.add_argument("--cap", type=int, default=300,
                    help="max real samples per batch (generated matches this)")
    ap.add_argument("--mode", choices=["vamp", "prior"], default="vamp")
    ap.add_argument("--color-by",
                    default="country,diet,non_westernized,sequencing_platform,DNA_extraction_kit,disease",
                    help="comma-separated metadata columns to colour the batch-effect PCA by")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run     = ROOT / args.run
    out_dir = ROOT / (args.out_dir or (args.run + "/evaluation"))
    out_dir.mkdir(parents=True, exist_ok=True)
    device  = torch.device(args.device)
    rng     = np.random.default_rng(args.seed)
    log, logfile = setup_logging("evaluate_" + Path(args.run.rstrip("/")).name)
    log_context(log, args=vars(args))

    ckpt = torch.load(run / "best_model.pt", map_location=device, weights_only=False)
    cfg  = ckpt["config"]
    log.info(f"run: {run}  out_dir: {out_dir}  mode: {args.mode}  "
             f"loss_mode: {cfg.get('loss_mode','elbo')}  "
             f"uz_type: {cfg.get('uz_type','xattn1')}")
    bundle = load_bundle(cfg, ROOT)
    model = build_model(ckpt, bundle, device)

    counts_all = bundle["dataset"].counts
    b_all      = bundle["b_n"].numpy()

    # readable batch labels (study_name) from metadata
    md = bundle["metadata"]
    idx2study = (md.groupby("batch_idx")["batch_label"].first().to_dict()
                 if "batch_label" in md.columns else {})

    def short(bid):
        s = str(idx2study.get(bid, f"batch{bid}"))
        return (s[:16] + "…") if len(s) > 17 else s

    # choose batches: an explicit --studies list, else the largest by size
    if args.studies:
        name2idx = {v: k for k, v in idx2study.items()}
        want     = [s.strip() for s in args.studies.split(",") if s.strip()]
        batches  = [name2idx[s] for s in want if s in name2idx]
        missing  = [s for s in want if s not in name2idx]
        if missing:
            print(f"[treevae] WARNING: studies not in this model's data: {missing}")
    else:
        uniq, cnt = np.unique(b_all, return_counts=True)
        ranked    = uniq[np.argsort(cnt)[::-1]]
        batches   = list(ranked if args.all_batches else ranked[: args.top_batches])

    # gather real + generated counts per batch
    per_batch = {}        # bid -> (real_counts, gen_counts)
    for bid in batches:
        idx = np.where(b_all == bid)[0]
        if len(idx) > args.cap:
            idx = rng.choice(idx, args.cap, replace=False)
        real_c = counts_all[idx].numpy()
        n = len(idx)
        _, gen_c = model.generate(int(bid), n, mode=args.mode,
                                  vamp_counts=counts_all, vamp_s=bundle["b_n"],
                                  return_counts=True)
        per_batch[bid] = (real_c, gen_c.cpu().numpy())
    print(f"[treevae] evaluating {len(batches)} batches "
          f"({', '.join(short(b) for b in batches)})")

    # ── ALPHA: 2x2 grid, per metric box-pairs across batches ───────────────────
    metrics = ["richness", "shannon", "simpson", "pielou"]
    a_rows  = []
    fig, axes = plt.subplots(2, 2, figsize=(max(10, 1.4 * len(batches)), 9))
    for ax, mtr in zip(axes.ravel(), metrics):
        positions, ticks, ticklabels = [], [], []
        for i, bid in enumerate(batches):
            real_c, gen_c = per_batch[bid]
            rv = alpha_diversity(real_c)[mtr].values
            gv = alpha_diversity(gen_c)[mtr].values
            pr, pg = 2 * i, 2 * i + 0.8
            b1 = ax.boxplot(rv, positions=[pr], widths=0.7, patch_artist=True,
                            showfliers=False)
            b2 = ax.boxplot(gv, positions=[pg], widths=0.7, patch_artist=True,
                            showfliers=False)
            for b, c in [(b1, REAL_C), (b2, GEN_C)]:
                for box in b["boxes"]:
                    box.set_facecolor(c); box.set_alpha(0.65)
                for med in b["medians"]:
                    med.set_color("black")
            ticks.append(pr + 0.4); ticklabels.append(short(bid))
            if mtr == "richness":
                a_rows.append(dict(batch=short(bid), n=len(rv),
                                   real_richness=rv.mean(), gen_richness=gv.mean()))
        ax.set_xticks(ticks); ax.set_xticklabels(ticklabels, rotation=40, ha="right", fontsize=8)
        ax.set_title(mtr); ax.set_ylabel(mtr)
    # one shared legend
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=REAL_C, alpha=.65, label="real"),
                        Patch(facecolor=GEN_C, alpha=.65, label="generated")],
               loc="upper right", ncol=2)
    fig.suptitle("Alpha diversity by batch (real vs generated)", y=1.0, fontsize=14)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "alpha_by_batch.png", dpi=130, bbox_inches="tight")
    stamp_df(pd.DataFrame(a_rows)).to_csv(out_dir / "alpha_by_batch.csv", index=False)

    # ── BETA: one PCoA panel per batch (within-batch real+gen ordination) ──────
    ncol = min(4, len(batches)); nrow = int(np.ceil(len(batches) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.6 * nrow), squeeze=False)
    b_rows = []
    for ax, bid in zip(axes.ravel(), batches):
        real_c, gen_c = per_batch[bid]
        m = min(150, len(real_c), len(gen_c))
        ri = rng.choice(len(real_c), m, replace=False)
        gi = rng.choice(len(gen_c), m, replace=False)
        Pr = real_c[ri] / real_c[ri].sum(1, keepdims=True)
        Pg = gen_c[gi] / gen_c[gi].sum(1, keepdims=True)
        D  = bray_curtis_matrix(np.vstack([Pr, Pg]))
        co = pcoa(D)
        ax.scatter(co[:m, 0], co[:m, 1], s=10, alpha=.5, color=REAL_C, label="real")
        ax.scatter(co[m:, 0], co[m:, 1], s=10, alpha=.5, color=GEN_C, label="generated")
        bc_rr = D[:m, :m][np.triu_indices(m, 1)].mean()
        bc_rg = D[:m, m:].mean()
        ax.set_title(f"{short(bid)} (n={len(real_c)})\nBC r–r={bc_rr:.2f}  r–g={bc_rg:.2f}",
                     fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        b_rows.append(dict(batch=short(bid), n=len(real_c), bc_real_real=bc_rr,
                           bc_real_gen=bc_rg))
    for ax in axes.ravel()[len(batches):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8, loc="best")
    fig.suptitle("Beta diversity by batch — PCoA (Bray–Curtis), real vs generated", y=1.0,
                 fontsize=14)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "beta_by_batch.png", dpi=130, bbox_inches="tight")

    # ── BETA summary: per-batch mean BC real–real vs real–gen ──────────────────
    bdf = pd.DataFrame(b_rows)
    stamp_df(bdf).to_csv(out_dir / "beta_by_batch.csv", index=False)
    x = np.arange(len(bdf))
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(bdf)), 4.5))
    ax.bar(x - 0.2, bdf.bc_real_real, 0.4, color=REAL_C, alpha=.75, label="real–real (within real)")
    ax.bar(x + 0.2, bdf.bc_real_gen, 0.4, color=GEN_C, alpha=.75, label="real–gen")
    ax.set_xticks(x); ax.set_xticklabels(bdf.batch, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("mean Bray–Curtis")
    ax.set_title("Per-batch Bray–Curtis: real–gen close to real–real ⇒ good match")
    ax.legend()
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "beta_summary.png", dpi=130, bbox_inches="tight")

    print("\n=== alpha (richness, mean per batch) ===")
    print(pd.DataFrame(a_rows).to_string(index=False))
    print("\n=== beta (mean Bray–Curtis per batch) ===")
    print(bdf.to_string(index=False))
    print(f"\n[treevae] wrote alpha_by_batch.png, beta_by_batch.png, beta_summary.png to {out_dir}")

    # batch-free evaluation: every conditional model now has an exact batch-free
    # space (u), so this runs for all of them; unconditional models have no
    # covariate residual to remove, so there is nothing to show.
    if getattr(model, "n_levels", 1) > 1 and hasattr(model, "reconstruct"):
        debatched_section(model, bundle, out_dir, batches, args.cap, rng, device)
        plot_batch_effects(model, bundle, out_dir, args.color_by)
    else:
        print("[treevae] (skipping batch-free eval — model is unconditional)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
evaluate_suite.py — Wider fidelity suite to compare tree vs non-tree generators.

For several generative models trained on the SAME data bundle, generate
batch-conditional samples and score how faithfully they reproduce the real data:

  ALPHA diversity   Shannon, Simpson, richness — KS statistic + Mann–Whitney U
                    p-value comparing real vs generated per-sample distributions.
  BETA  diversity   PCoA on BOTH Bray–Curtis and Aitchison (CLR-Euclidean)
                    distance; mean within-real vs real–gen distance + the gap.
  SPARSITY          zero fraction + mean richness, real vs generated.
  DISTRIBUTION      MMD²(CLR), per-taxon mean & prevalence correlation, real-vs-
                    generated C2ST (5-fold logistic, 0.5 = indistinguishable).

Models are taken as a list of training run dirs; the model family (Tree VAE /
tree-free / MB-GAN) is read from each checkpoint's model_type.  All runs must
share the same cohort (same data config); the bundle is built once from the first
run (use the Tree run first so the tree masks are present).

Usage:
    python experiments/evaluate_suite.py \
        --runs outputs/treevae/hmc,outputs/treevae/hmc_flat,outputs/treevae/hmc_mbgan \
        --out-dir outputs/treevae/suite_hmc --top-batches 8 --cap 300
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import load_bundle, build_model   # noqa: E402
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df   # noqa: E402

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
except Exception:
    LogisticRegression = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

REAL_C = "#3b75af"
MODEL_C = {"tree": "#2ca02c", "flat": "#d62728", "mbgan": "#9467bd",
           "dm_tree": "#1f77b4", "dm_flat": "#17becf",
           "ltn_cov": "#e377c2", "ln_cov": "#7f7f7f"}
NICE = {"tree": "LTN", "flat": "LN", "mbgan": "MB-GAN",
        "dm_tree": "DTM", "dm_flat": "DM",
        "ltn_cov": "LTN-Cov", "ln_cov": "LN-Cov"}


# ── metrics ───────────────────────────────────────────────────────────────────
def clr(P, eps=1e-6):
    P = np.clip(P, eps, None); L = np.log(P); return L - L.mean(1, keepdims=True)


def alpha_div(counts):
    c = counts.astype(float); tot = c.sum(1, keepdims=True)
    p = np.divide(c, tot, out=np.zeros_like(c), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.where(p > 0, np.log(p), 0.0)
    return dict(richness=(c > 0).sum(1).astype(float),
                shannon=-(p * lp).sum(1),
                simpson=1.0 - (p ** 2).sum(1))


def rbf_mmd2(X, Y):
    Z = np.vstack([X, Y]); d2 = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    g = 1.0 / (np.median(d2[d2 > 0]) + 1e-12)
    k = lambda A, B: np.exp(-g * ((A[:, None] - B[None]) ** 2).sum(-1))
    return float(k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean())


def bray_curtis(A, B):
    num = np.abs(A[:, None] - B[None]).sum(-1); den = (A[:, None] + B[None]).sum(-1) + 1e-12
    return num / den


def aitchison_counts(Ac, Bc, pseudo=0.5):
    """Aitchison distance with multiplicative-replacement pseudocount (finite on zeros)."""
    Pa = (Ac + pseudo) / (Ac + pseudo).sum(1, keepdims=True)
    Pb = (Bc + pseudo) / (Bc + pseudo).sum(1, keepdims=True)
    Ca, Cb = clr(Pa), clr(Pb)
    return np.sqrt(((Ca[:, None] - Cb[None]) ** 2).sum(-1))


def safe_corr(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")          # one side constant (e.g. GAN prevalence ≡ 1)
    return float(np.corrcoef(a, b)[0, 1])


def c2st(real_clr, gen_clr, seed=0):
    if LogisticRegression is None:
        return float("nan")
    n = min(len(real_clr), len(gen_clr)); rng = np.random.default_rng(seed)
    X = np.vstack([real_clr[rng.choice(len(real_clr), n, replace=False)],
                   gen_clr[rng.choice(len(gen_clr), n, replace=False)]])
    y = np.r_[np.zeros(n), np.ones(n)]
    return float(cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=5).mean())


def pcoa(dist, k=2):
    n = dist.shape[0]; J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (dist ** 2) @ J
    w, V = np.linalg.eigh(B); idx = np.argsort(w)[::-1][:k]
    return V[:, idx] * np.sqrt(np.clip(w[idx], 0, None))


def generate_pooled(model, bundle, batches, cap, rng, device):
    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    reals, gens = [], []
    for bid in batches:
        idx = np.where(b_all.numpy() == bid)[0]
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        reals.append(counts_all[idx].numpy())
        _, gc = model.generate(int(bid), len(idx), mode="vamp",
                               vamp_counts=counts_all, vamp_s=b_all, return_counts=True)
        gens.append(gc.cpu().numpy())
    return np.concatenate(reals), np.concatenate(gens)


def score_model(real_c, gen_c, rng):
    rp = real_c / real_c.sum(1, keepdims=True)
    gp = gen_c / gen_c.sum(1, keepdims=True)
    ar, ag = alpha_div(real_c), alpha_div(gen_c)
    m = min(600, len(rp), len(gp))
    ri = rng.choice(len(rp), m, replace=False)
    gi = rng.choice(len(gp), m, replace=False)
    bc_rr = bray_curtis(rp[ri], rp[ri])[np.triu_indices(m, 1)].mean()
    bc_rg = bray_curtis(rp[ri], gp[gi]).mean()
    ai_rr = aitchison_counts(real_c[ri], real_c[ri])[np.triu_indices(m, 1)].mean()
    ai_rg = aitchison_counts(real_c[ri], gen_c[gi]).mean()
    row = {
        # alpha diversity (KS statistic ↓ + Mann–Whitney p ↑ ⇒ distributions match)
        "shannon_KS (↓)":   ks_2samp(ar["shannon"], ag["shannon"]).statistic,
        "shannon_MWU_p (↑)": mannwhitneyu(ar["shannon"], ag["shannon"]).pvalue,
        "simpson_KS (↓)":   ks_2samp(ar["simpson"], ag["simpson"]).statistic,
        "richness_real":    ar["richness"].mean(),
        "richness_gen":     ag["richness"].mean(),
        "richness_err (↓)": abs(ag["richness"].mean() - ar["richness"].mean()),
        # sparsity / zero structure
        "zero_frac_real":   float((real_c == 0).mean()),
        "zero_frac_gen":    float((gen_c == 0).mean()),
        # beta diversity (gap ↓ ⇒ real–gen as close as real–real)
        "BC_gap (↓)":       abs(bc_rg - bc_rr),
        "Aitchison_gap (↓)": abs(ai_rg - ai_rr),
        # distributional
        "MMD2_clr (↓)":     rbf_mmd2(clr(rp[ri]), clr(gp[gi])),
        "taxon_mean_r (↑)": safe_corr(rp.mean(0), gp.mean(0)),
        "taxon_prev_r (↑)": safe_corr((real_c > 0).mean(0), (gen_c > 0).mean(0)),
        "C2ST_acc (→0.5)":  c2st(clr(rp[ri]), clr(gp[gi])),
    }
    return row, dict(rp=rp[ri], gp=gp[gi], shannon_r=ar["shannon"], shannon_g=ag["shannon"],
                     simpson_r=ar["simpson"], simpson_g=ag["simpson"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated training run dirs")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--top-batches", type=int, default=8)
    ap.add_argument("--cap", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    run_dirs = [ROOT / r.strip() for r in args.runs.split(",") if r.strip()]
    out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device); rng = np.random.default_rng(args.seed)
    log, logfile = setup_logging("evaluate_suite")
    log_context(log, args=vars(args))

    # bundle from the first run (Tree run → tree masks present)
    ckpt0 = torch.load(run_dirs[0] / "best_model.pt", map_location=device, weights_only=False)
    bundle = load_bundle(ckpt0["config"], ROOT)
    b_all = bundle["b_n"].numpy()
    uniq, cnt = np.unique(b_all, return_counts=True)
    batches = list(uniq[np.argsort(cnt)[::-1]][: args.top_batches])
    md = bundle["metadata"]
    idx2lab = (md.groupby("batch_idx")["batch_label"].first().to_dict()
               if "batch_label" in md.columns else {})
    print(f"[suite] cohort K={bundle['K']} batches={bundle['n_batches']}; "
          f"evaluating {len(batches)} largest batches, cap={args.cap}")

    rows, extras, names = [], {}, []
    for rd in run_dirs:
        ck = torch.load(rd / "best_model.pt", map_location=device, weights_only=False)
        mtype = ck.get("model_type", "tree")
        if ck["K"] != bundle["K"]:
            raise ValueError(f"{rd} K={ck['K']} != cohort K={bundle['K']} — not the same cohort")
        model = build_model(ck, bundle, device)
        real_c, gen_c = generate_pooled(model, bundle, batches, args.cap, rng, device)
        row, ex = score_model(real_c, gen_c, rng)
        row = {"model": NICE.get(mtype, mtype), "model_type": mtype, **row}
        rows.append(row); extras[mtype] = ex; names.append(mtype)
        print(f"[suite] {NICE.get(mtype, mtype):10s}  BC_gap={row['BC_gap (↓)']:.4f}  "
              f"Aitch_gap={row['Aitchison_gap (↓)']:.4f}  MMD2={row['MMD2_clr (↓)']:.4f}  "
              f"C2ST={row['C2ST_acc (→0.5)']:.3f}  shannonKS={row['shannon_KS (↓)']:.3f}")

    df = pd.DataFrame(rows)
    stamp_df(df).to_csv(out / "fidelity_suite.csv", index=False)
    print("\n=== fidelity suite ===")
    show = ["model", "shannon_KS (↓)", "simpson_KS (↓)", "richness_err (↓)",
            "zero_frac_gen", "BC_gap (↓)", "Aitchison_gap (↓)", "MMD2_clr (↓)",
            "taxon_mean_r (↑)", "taxon_prev_r (↑)", "C2ST_acc (→0.5)"]
    print(df[show].to_string(index=False))
    print(f"(real zero_frac={rows[0]['zero_frac_real']:.3f}, "
          f"real richness={rows[0]['richness_real']:.1f})")

    # ── FIG 1: alpha diversity distributions (Shannon, Simpson) real vs models ──
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric in zip(axes, ["shannon", "simpson"]):
        r = extras[names[0]][f"{metric}_r"]
        ax.hist(r, bins=40, density=True, color=REAL_C, alpha=.5, label="real")
        for mt in names:
            ax.hist(extras[mt][f"{metric}_g"], bins=40, density=True, histtype="step",
                    lw=2, color=MODEL_C.get(mt, "k"), label=NICE.get(mt, mt))
        ax.set_title(f"{metric} (real vs generated)"); ax.set_xlabel(metric); ax.legend(fontsize=8)
    fig.suptitle("Alpha diversity distributions", y=1.02, fontsize=13)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "alpha_distributions.png", dpi=130, bbox_inches="tight")

    # ── FIG 2: beta PCoA (Bray–Curtis), real vs each model ─────────────────────
    nM = len(names)
    fig, axes = plt.subplots(1, nM, figsize=(4.6 * nM, 4.4), squeeze=False)
    for ax, mt in zip(axes[0], names):
        ex = extras[mt]; m = len(ex["rp"])
        D = bray_curtis(np.vstack([ex["rp"], ex["gp"]]), np.vstack([ex["rp"], ex["gp"]]))
        co = pcoa(D)
        ax.scatter(co[:m, 0], co[:m, 1], s=10, alpha=.5, color=REAL_C, label="real")
        ax.scatter(co[m:, 0], co[m:, 1], s=10, alpha=.5, color=MODEL_C.get(mt, "k"),
                   label=NICE.get(mt, mt))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{NICE.get(mt, mt)} — PCoA (Bray–Curtis)")
        ax.legend(fontsize=8)
    fig.suptitle("Beta diversity: real vs generated (Bray–Curtis PCoA)", y=1.03, fontsize=13)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "beta_pcoa.png", dpi=130, bbox_inches="tight")

    # ── FIG 3: key metric bars across models ───────────────────────────────────
    bar_metrics = ["BC_gap (↓)", "Aitchison_gap (↓)", "MMD2_clr (↓)", "richness_err (↓)",
                   "shannon_KS (↓)", "C2ST_acc (→0.5)"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, mt_metric in zip(axes.ravel(), bar_metrics):
        vals = [df[df.model_type == mt][mt_metric].values[0] for mt in names]
        ax.bar(range(nM), vals, color=[MODEL_C.get(mt, "k") for mt in names], alpha=.85)
        ax.set_xticks(range(nM)); ax.set_xticklabels([NICE.get(mt, mt) for mt in names], fontsize=8)
        ax.set_title(mt_metric, fontsize=10)
        if "→0.5" in mt_metric:
            ax.axhline(0.5, color="k", ls="--", lw=1)
    fig.suptitle("Fidelity metrics across generators (tree vs non-tree)", y=1.0, fontsize=13)
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out / "fidelity_bars.png", dpi=130, bbox_inches="tight")

    print(f"\n[suite] wrote fidelity_suite.csv, alpha_distributions.png, beta_pcoa.png, "
          f"fidelity_bars.png to {out}")


if __name__ == "__main__":
    main()

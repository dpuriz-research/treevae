"""
compare_models.py — MrVI vs MrVI-Hurdle vs MrVI-Hurdle-V2 vs MrVI-Hurdle-V3 comparison.

Outputs
-------
  umap_figure.pdf       — N×4 UMAP grid (u and z latents, all models,
                           coloured by s_n condition and b_n batch)
  comparison_figure.pdf — 3×4 grid: training curves, zero-prediction
                           diagnostics, per-taxon reconstruction quality

Usage
-----
  python compare_models.py
  python compare_models.py --batch-size 512 --device cpu
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Dirichlet
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
import umap as umap_lib

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).parent))
import mrvi            as base_module
import mrvi_hurdle     as hurdle_module
import mrvi_hurdle_v2  as hurdle_v2_module
import mrvi_hurdle_v3  as hurdle_v3_module
from mrvi_hurdle import masked_dirichlet_log_prob
from dataset     import load_and_preprocess


# ── Paths ─────────────────────────────────────────────────────────────────────

DATA_DIR      = Path("curatedMetagenomicData_output")
BASE_OUT      = Path("mrvi_output")
HURDLE_OUT    = Path("mrvi_hurdle_output")
HURDLE_V2_OUT = Path("mrvi_hurdle_v2_output")
HURDLE_V3_OUT = Path("mrvi_hurdle_v3_output")
FIG_UMAP      = Path("umap_figure.pdf")
FIG_COMPARE   = Path("comparison_figure.pdf")

MODELS = {
    "base":      {"label": "MrVI",          "color": "#4C72B0", "out": BASE_OUT},
    "hurdle":    {"label": "Hurdle v1",      "color": "#DD8452", "out": HURDLE_OUT},
    "hurdle_v2": {"label": "Hurdle v2",      "color": "#2ca02c", "out": HURDLE_V2_OUT},
    "hurdle_v3": {"label": "Hurdle v3",      "color": "#9467bd", "out": HURDLE_V3_OUT},
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data(data_dir: Path, taxa_csv: Path) -> dict:
    """Delegates to load_and_preprocess with the exact saved taxa list."""
    taxa_override = pd.read_csv(taxa_csv)["taxon"].tolist()
    return load_and_preprocess(data_dir, taxa_override=taxa_override)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(module, ckpt_path: Path, device: str):
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = module.MrVI(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def _infer_base(model, x, s, b, subj, age_cat):
    mu, scale      = model.encoder(x, s)
    z_base, eps    = model.uz(mu, s, age_cat)
    z_n            = z_base + eps
    h_n, phi, _, _ = model.decoder(z_n, b)

    alpha_n = h_n * phi + 1e-3
    x_safe  = x.clamp(min=1e-6)
    x_safe  = x_safe / x_safe.sum(-1, keepdim=True)
    logp    = Dirichlet(alpha_n, validate_args=False).log_prob(x_safe)

    return dict(u=mu.cpu().numpy(), z=z_n.cpu().numpy(),
                h=h_n.cpu().numpy(), logp=logp.cpu().numpy(),
                phi=float(phi.item()))


@torch.no_grad()
def _infer_hurdle(model, x, s, b, subj, age_cat):
    mu, scale                 = model.encoder(x, s)
    z_base, eps               = model.uz(mu, s, age_cat)
    z_n                       = z_base + eps
    h_n, phi, v_n, dec_logits = model.decoder(z_n, b)

    # v1 gate: Linear(L,G) on v_n;  v2 gate: gene_logit only, uses dec_logits
    if hasattr(model.hurdle_gate, "linear"):
        _, pi_h = model.hurdle_gate(v_n.detach())
    else:
        _, pi_h = model.hurdle_gate(dec_logits)

    mask     = (x > 0).float()
    h_masked = h_n * mask
    h_tilde  = h_masked / h_masked.sum(-1, keepdim=True).clamp(min=1e-8)
    alpha_n  = (h_tilde * phi).clamp(min=1e-6)
    x_masked = x * mask
    x_tilde  = x_masked / x_masked.sum(-1, keepdim=True).clamp(min=1e-8)

    dir_logp    = masked_dirichlet_log_prob(x_tilde, alpha_n, mask)
    hurdle_logp = (
          mask * torch.log((1 - pi_h).clamp(min=1e-7))
        + (1 - mask) * torch.log(pi_h.clamp(min=1e-7))
    ).sum(-1)

    return dict(u=mu.cpu().numpy(), z=z_n.cpu().numpy(),
                h=h_n.cpu().numpy(), pi_h=pi_h.cpu().numpy(),
                dir_logp=dir_logp.cpu().numpy(),
                hurdle_logp=hurdle_logp.cpu().numpy(),
                logp=(dir_logp + hurdle_logp).cpu().numpy(),
                phi=float(phi.item()))


def run_inference(infer_fn, model, data: dict, device: str,
                  batch_size: int = 256) -> dict:
    X, s_n, b_n       = data["X"], data["s_n"], data["b_n"]
    subj_n, age_cat_n = data["subj_n"], data["age_cat_n"]
    parts = []
    for i in range(0, len(X), batch_size):
        sl = slice(i, i + batch_size)
        def t(a, dt): return torch.tensor(a[sl], dtype=dt).to(device)
        parts.append(infer_fn(
            model,
            t(X, torch.float32), t(s_n, torch.long), t(b_n, torch.long),
            t(subj_n, torch.long), t(age_cat_n, torch.long),
        ))
    keys = parts[0].keys()
    out  = {}
    for k in keys:
        v0 = parts[0][k]
        if isinstance(v0, np.ndarray):
            out[k] = np.concatenate([p[k] for p in parts], axis=0)
        else:
            out[k] = parts[-1][k]
    return out


# ── Metrics ───────────────────────────────────────────────────────────────────

def spearman_per_taxon(x_true, x_pred):
    return np.array([
        (lambda r, _: r if np.isfinite(r) else 0.0)(*spearmanr(x_true[:, g], x_pred[:, g]))
        for g in range(x_true.shape[1])
    ])


def mse_per_taxon(x_true, x_pred):
    return ((x_true - x_pred) ** 2).mean(0)


def pr_curve_micro(scores, labels, n_thresh=200):
    fs = scores.ravel(); fl = labels.ravel().astype(bool)
    thr = np.linspace(fs.min(), fs.max(), n_thresh)
    recs, precs = [], []
    for t in thr:
        p  = fs >= t
        tp = (p & fl).sum(); fp = (p & ~fl).sum(); fn = (~p & fl).sum()
        precs.append(tp / (tp + fp + 1e-9))
        recs.append(tp  / (tp + fn + 1e-9))
    rec, prec = np.array(recs), np.array(precs)
    order = np.argsort(rec)
    return rec, prec, float(np.trapezoid(prec[order], rec[order]))


# ── UMAP figure — 3 rows × 4 cols ────────────────────────────────────────────

def _make_palette(labels, cmap="tab20"):
    uniq   = sorted(set(labels))
    colors = plt.colormaps[cmap].resampled(max(len(uniq), 2))
    return {u: colors(i / max(len(uniq) - 1, 1)) for i, u in enumerate(uniq)}, uniq


def plot_umaps(results: dict, metadata: pd.DataFrame, out_path: Path):
    """3 rows × 4 cols: one row per model, cols = u/z × condition/batch."""
    print("  Computing UMAPs (6 embeddings) …", flush=True)
    kw   = dict(n_neighbors=30, min_dist=0.25, metric="euclidean",
                random_state=42, verbose=False, low_memory=True)
    embs = {f"{k}_{space}": umap_lib.UMAP(**kw).fit_transform(results[k][space])
            for k in results for space in ("u", "z")}

    condition  = metadata["sample_label"].values
    batch      = metadata["batch_label"].values
    cond_pal,  cond_uniq  = _make_palette(condition, "tab20")
    batch_pal, batch_uniq = _make_palette(batch,     "tab20b")

    row_keys   = list(results.keys())          # e.g. ["base", "hurdle", "hurdle_v2"]
    row_labels = [MODELS[k]["label"] for k in row_keys]

    fig, axes = plt.subplots(len(row_keys), 4,
                             figsize=(24, 5.5 * len(row_keys)))
    if len(row_keys) == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle("Latent-space UMAPs — condition (s_n) and batch (b_n)",
                 fontsize=13, fontweight="bold")

    for ri, (key, label) in enumerate(zip(row_keys, row_labels)):
        configs = [
            (f"{key}_u", condition, cond_pal,  cond_uniq,  f"{label}  u — condition"),
            (f"{key}_u", batch,     batch_pal, batch_uniq, f"{label}  u — batch"),
            (f"{key}_z", condition, cond_pal,  cond_uniq,  f"{label}  z — condition"),
            (f"{key}_z", batch,     batch_pal, batch_uniq, f"{label}  z — batch"),
        ]
        for ci, (emb_key, labels, pal, uniq, title) in enumerate(configs):
            ax  = axes[ri, ci]
            emb = embs[emb_key]
            ax.scatter(emb[:, 0], emb[:, 1], c=[pal[l] for l in labels],
                       s=2, alpha=0.35, linewidths=0)
            ax.set_title(title, fontsize=9, pad=4)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel("UMAP 1", fontsize=7); ax.set_ylabel("UMAP 2", fontsize=7)
            if len(uniq) <= 20:
                handles = [Line2D([0], [0], marker="o", color="w",
                                  markerfacecolor=pal[u], markersize=5, label=u)
                           for u in uniq]
                ax.legend(handles=handles, fontsize=5, markerscale=1.1,
                          loc="lower right", framealpha=0.6,
                          ncol=max(1, len(uniq) // 8))

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ── Comparison figure — 3 rows × 4 cols ──────────────────────────────────────

def plot_comparison(results: dict, data: dict, histories: dict,
                    out_path: Path):
    X         = data["X"]
    metadata  = data["metadata"]
    taxa_info = data["taxa_info"]

    true_zero     = (X == 0)
    obs_zero_rate = true_zero.mean(0)

    # Pre-compute per-model metrics
    r_spe  = {k: spearman_per_taxon(X, results[k]["h"]) for k in results}
    mse    = {k: mse_per_taxon(X, results[k]["h"])      for k in results}
    pr     = {}
    for k in results:
        if "pi_h" in results[k]:
            pr[k] = pr_curve_micro(results[k]["pi_h"],    true_zero)
        else:
            pr[k] = pr_curve_micro(1.0 - results[k]["h"], true_zero)

    fig = plt.figure(figsize=(22, 18))
    gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.38)

    def color(k): return MODELS[k]["color"]
    def label(k): return MODELS[k]["label"]

    # ── ROW 0: Training curves ───────────────────────────────────────────────

    ax = fig.add_subplot(gs[0, :2])
    for k, hist in histories.items():
        if hist is None: continue
        col = color(k)
        if "recon" in hist.columns:
            ax.plot(hist["epoch"], hist["recon"],
                    color=col, lw=1.8, label=f"{label(k)} recon")
        if "dir_loss" in hist.columns:
            ax.plot(hist["epoch"], hist["dir_loss"],
                    color=col, lw=1.8, label=f"{label(k)} dir")
            ax.plot(hist["epoch"], hist["hurdle_loss"],
                    color=col, lw=1.0, ls="--", alpha=0.6,
                    label=f"{label(k)} BCE")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Training — reconstruction losses")
    ax.legend(fontsize=7); ax.grid(True, lw=0.3)

    ax = fig.add_subplot(gs[0, 2])
    for k, hist in histories.items():
        if hist is None: continue
        ax.plot(hist["epoch"], hist["kl_u"],
                color=color(k), lw=1.5, label=f"{label(k)} KL_u")
    ax.set_xlabel("Epoch"); ax.set_ylabel("KL_u")
    ax.set_title("Training — KL divergence")
    ax.legend(fontsize=7); ax.grid(True, lw=0.3)

    ax = fig.add_subplot(gs[0, 3])
    for k, hist in histories.items():
        if hist is None: continue
        ax.plot(hist["epoch"], hist["phi"],
                color=color(k), lw=1.5, label=f"{label(k)} ϕ")
    ax.set_xlabel("Epoch"); ax.set_ylabel("ϕ")
    ax.set_title("Training — Dirichlet precision ϕ")
    ax.legend(fontsize=7); ax.grid(True, lw=0.3)

    # ── ROW 1: Zero-prediction diagnostics ──────────────────────────────────

    ax = fig.add_subplot(gs[1, 0])
    for k, (rec, prec, auc) in pr.items():
        ax.plot(rec, prec, color=color(k), lw=1.8,
                label=f"{label(k)}  AUC={auc:.3f}")
    ax.axhline(true_zero.mean(), color="gray", ls="--", lw=1.0,
               label=f"Chance={true_zero.mean():.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Zero-entry Precision-Recall\n(micro-averaged)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=7); ax.grid(True, lw=0.3)

    # Hurdle gate calibration — prefer latest version available
    hurdle_key = ("hurdle_v3" if "hurdle_v3" in results else
                  "hurdle_v2" if "hurdle_v2" in results else "hurdle")
    if hurdle_key in results and "pi_h" in results[hurdle_key]:
        ax  = fig.add_subplot(gs[1, 1])
        mpi = results[hurdle_key]["pi_h"].mean(0)
        prev_vals = taxa_info.set_index("taxon").reindex(data["taxa"])["prevalence"].values
        sc  = ax.scatter(mpi, obs_zero_rate, s=5, alpha=0.4,
                         c=prev_vals, cmap="plasma_r", vmin=0, vmax=1)
        bins    = np.linspace(0, 1, 11)
        bin_idx = np.clip(np.digitize(mpi, bins) - 1, 0, 9)
        bx = [(bins[k2] + bins[k2+1]) / 2 for k2 in range(10)]
        by = [obs_zero_rate[bin_idx == k2].mean()
              if (bin_idx == k2).any() else np.nan for k2 in range(10)]
        ax.plot(bx, by, "o-", color="black", ms=5, lw=1.5, label="Binned mean")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
        r_cal = spearmanr(mpi, obs_zero_rate)[0]
        ax.set_xlabel("Mean π_h per taxon")
        ax.set_ylabel("Observed zero rate")
        ax.set_title(f"Hurdle gate calibration  ({label(hurdle_key)}, r={r_cal:.3f})")
        fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02).set_label("prevalence", fontsize=7)
        ax.legend(fontsize=7); ax.grid(True, lw=0.3)

    ax   = fig.add_subplot(gs[1, 2])
    az   = true_zero.sum(1).astype(float)
    rng  = np.random.default_rng(0)
    ss   = rng.choice(len(az), size=min(2000, len(az)), replace=False)
    for k in results:
        if "pi_h" in results[k]:
            pz = results[k]["pi_h"].sum(1)
        else:
            pz = (results[k]["h"] < results[k]["h"].mean(1, keepdims=True)).sum(1).astype(float)
        r  = spearmanr(az, pz)[0]
        ax.scatter(az[ss], pz[ss], s=3, alpha=0.25, color=color(k),
                   label=f"{label(k)} r={r:.2f}")
    ax.plot([0, az.max()*1.02], [0, az.max()*1.02], "k--", lw=0.8)
    ax.set_xlabel("Actual zeros per sample")
    ax.set_ylabel("Predicted zeros per sample")
    ax.set_title("Zero-count prediction")
    ax.legend(fontsize=7); ax.grid(True, lw=0.3)

    ax = fig.add_subplot(gs[1, 3])
    logps    = [results[k]["logp"] for k in results]
    labels_v = [label(k) for k in results]
    colors_v = [color(k) for k in results]
    vp = ax.violinplot(logps, positions=range(len(logps)),
                       showmedians=True, widths=0.6)
    for body, col in zip(vp["bodies"], colors_v):
        body.set_facecolor(col); body.set_alpha(0.7)
    vp["cmedians"].set_color("black")
    for pos, k in enumerate(results):
        m = np.median(results[k]["logp"])
        ax.text(pos, m, f" {m:.0f}", va="center", fontsize=6)
    ax.set_xticks(range(len(logps)))
    ax.set_xticklabels(labels_v, fontsize=7)
    ax.set_ylabel("log p(x) per sample")
    ax.set_title("Per-sample log-likelihood\n⚠ different decompositions")
    ax.grid(True, axis="y", lw=0.3)

    # ── ROW 2: Per-taxon reconstruction quality ─────────────────────────────

    sm = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(obs_zero_rate.min(),
                                                  obs_zero_rate.max()))

    # Spearman r scatter — if 3 models, compare v1 hurdle vs v2 hurdle (base on diagonal)
    ax    = fig.add_subplot(gs[2, 0])
    k_ref = "base"
    for k in results:
        if k == k_ref: continue
        lo = min(r_spe[k_ref].min(), r_spe[k].min()) - 0.02
        hi = max(r_spe[k_ref].max(), r_spe[k].max()) + 0.02
        ax.scatter(r_spe[k_ref], r_spe[k], s=5, alpha=0.4,
                   c=obs_zero_rate, cmap="viridis",
                   label=label(k))
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    for k in results:
        if k == k_ref: continue
        pct = (r_spe[k] > r_spe[k_ref]).mean() * 100
        ax.text(0.04, 0.93 - list(results).index(k) * 0.07,
                f"{label(k)} better: {pct:.0f}%",
                transform=ax.transAxes, fontsize=7,
                color=color(k))
    ax.set_xlabel(f"{label(k_ref)} Spearman r")
    ax.set_ylabel("Other model Spearman r")
    ax.set_title("Per-taxon Spearman r vs MrVI\n(colour = zero rate)")
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02).set_label("zero rate", fontsize=7)
    ax.grid(True, lw=0.3)

    ax  = fig.add_subplot(gs[2, 1])
    qb  = np.quantile(obs_zero_rate, [0, 0.25, 0.5, 0.75, 1.0])
    qi  = np.clip(np.digitize(obs_zero_rate, qb[:-1]) - 1, 0, 3)
    n_m = len(results)
    w   = 0.7 / n_m
    for mi, k in enumerate(results):
        offsets = np.arange(4) + (mi - n_m / 2 + 0.5) * w
        vals    = [np.nanmedian(r_spe[k][qi == q]) for q in range(4)]
        ax.bar(offsets, vals, w, color=color(k), alpha=0.85,
               label=label(k))
        for xo, v in zip(offsets, vals):
            ax.text(xo, v + 0.004, f"{v:.2f}", ha="center", fontsize=5.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Q1\ndense", "Q2", "Q3", "Q4\nsparse"], fontsize=8)
    ax.set_ylabel("Median Spearman r")
    ax.set_title("Reconstruction by sparsity quartile")
    ax.legend(fontsize=7); ax.grid(True, axis="y", lw=0.3)

    ax  = fig.add_subplot(gs[2, 2])
    lm  = {k: np.log10(mse[k].clip(1e-12)) for k in results}
    k_list = list(results)
    # Show base vs each hurdle model
    for k in k_list[1:]:
        lo2 = min(lm[k_ref].min(), lm[k].min())
        hi2 = max(lm[k_ref].max(), lm[k].max())
        ax.scatter(lm[k_ref], lm[k], s=5, alpha=0.4, c=obs_zero_rate,
                   cmap="viridis", label=label(k))
    ax.plot([lo2, hi2], [lo2, hi2], "k--", lw=0.8)
    for k in k_list[1:]:
        pct = (mse[k] < mse[k_ref]).mean() * 100
        ax.text(0.04, 0.93 - k_list[1:].index(k) * 0.07,
                f"{label(k)} lower MSE: {pct:.0f}%",
                transform=ax.transAxes, fontsize=7,
                color=color(k))
    ax.set_xlabel(f"log₁₀ MSE  {label(k_ref)}")
    ax.set_ylabel("log₁₀ MSE  other")
    ax.set_title("Per-taxon MSE (log scale)\n(colour = zero rate)")
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02).set_label("zero rate", fontsize=7)
    ax.grid(True, lw=0.3)

    ax = fig.add_subplot(gs[2, 3])
    conds     = metadata["sample_label"].values
    counts    = {c: (conds == c).sum() for c in set(conds)}
    top_conds = sorted(counts, key=counts.get, reverse=True)[:12]
    # Use latest hurdle version available
    hk = ("hurdle_v3" if "hurdle_v3" in results else
          "hurdle_v2" if "hurdle_v2" in results else "hurdle")
    if "pi_h" in results[hk]:
        mps   = results[hk]["pi_h"].mean(1)
        data_c = [mps[conds == c] for c in top_conds]
        order  = np.argsort([np.median(d) for d in data_c])
        bp = ax.boxplot(
            [data_c[i] for i in order],
            patch_artist=True, medianprops=dict(color="black", lw=1.5),
            flierprops=dict(marker=".", markersize=1.5, alpha=0.3),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color(hk)); patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(top_conds) + 1))
        ax.set_xticklabels([top_conds[i] for i in order],
                           rotation=40, ha="right", fontsize=6.5)
        ax.set_title(f"Hurdle gate by s_n condition\n({label(hk)}, top 12)")
    else:
        ax.text(0.5, 0.5, "No hurdle model", ha="center",
                va="center", transform=ax.transAxes)
    ax.set_ylabel("Mean π_h per sample")
    ax.grid(True, axis="y", lw=0.3)

    fig.suptitle("MrVI vs MrVI-Hurdle v1 / v2 / v3 — Model Comparison",
                 fontsize=14, fontweight="bold", y=1.005)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(results: dict, data: dict):
    X         = data["X"]
    true_zero = (X == 0)
    obs_zero  = true_zero.mean(0)
    sparse    = obs_zero >= np.quantile(obs_zero, 0.75)

    r_spe = {k: spearman_per_taxon(X, results[k]["h"]) for k in results}
    mse   = {k: mse_per_taxon(X, results[k]["h"])      for k in results}
    pr    = {}
    for k in results:
        if "pi_h" in results[k]:
            pr[k] = pr_curve_micro(results[k]["pi_h"],    true_zero)[2]
        else:
            pr[k] = pr_curve_micro(1.0 - results[k]["h"], true_zero)[2]

    keys = list(results)
    W    = 44
    col_w = 9

    print("\n" + "=" * (W + col_w * len(keys) + 2 * len(keys)))
    print(f"{'Metric':<{W}}" + "".join(f"  {MODELS[k]['label']:>{col_w}}" for k in keys))
    print("-" * (W + col_w * len(keys) + 2 * len(keys)))

    def row(label, vals, fmt=".3f"):
        print(f"{label:<{W}}" + "".join(f"  {v:>{col_w}{fmt}}" for v in vals))

    row("Median sample log-likelihood *",
        [np.median(results[k]["logp"]) for k in keys], ".2f")
    row("Median per-taxon Spearman r",
        [np.nanmedian(r_spe[k]) for k in keys])
    row("  └ sparse taxa only (Q4)",
        [np.nanmedian(r_spe[k][sparse]) for k in keys])
    row("Median per-taxon MSE  (×1e-5)",
        [np.median(mse[k]) * 1e5 for k in keys], ".3f")
    row("Zero-entry PR-AUC",
        [pr[k] for k in keys])

    k_ref = keys[0]
    for k in keys[1:]:
        pct_r   = (r_spe[k] > r_spe[k_ref]).mean() * 100
        pct_mse = (mse[k]   < mse[k_ref]  ).mean() * 100
        print(f"\n  vs {label(k_ref)}: {MODELS[k]['label']}")
        print(f"    Spearman r better: {pct_r:.1f}% of taxa")
        print(f"    MSE lower:         {pct_mse:.1f}% of taxa")

    for k in keys:
        if "pi_h" not in results[k]: continue
        r_cal = spearmanr(results[k]["pi_h"].mean(0), obs_zero)[0]
        r_zc  = spearmanr(results[k]["pi_h"].sum(1),
                          true_zero.sum(1).astype(float))[0]
        print(f"\n  {MODELS[k]['label']} gate diagnostics:")
        print(f"    Calibration Spearman r:  {r_cal:.3f}")
        print(f"    Zero-count Spearman r:   {r_zc:.3f}")
        print(f"    Mean π_h:                {results[k]['pi_h'].mean():.3f}")
        print(f"    Final ϕ:                 {results[k]['phi']:.2f}")

    print(f"\n  * log-likelihood scales differ across model types.")
    print("=" * (W + col_w * len(keys) + 2 * len(keys)) + "\n")


def label(k): return MODELS[k]["label"]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device",     type=str, default=None)
    args = p.parse_args()

    if args.device:
        device = args.device
    elif torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Device: {device}")

    print("Loading data …")
    data = load_data(DATA_DIR, BASE_OUT / "feature_taxa.csv")
    print(f"  N={len(data['X'])}  G={data['X'].shape[1]}")

    # ── Load models (skip any whose checkpoint is missing) ───────────────────
    module_map = {
        "base":      (base_module,       BASE_OUT),
        "hurdle":    (hurdle_module,      HURDLE_OUT),
        "hurdle_v2": (hurdle_v2_module,   HURDLE_V2_OUT),
        "hurdle_v3": (hurdle_v3_module,   HURDLE_V3_OUT),
    }
    models = {}
    for key, (mod, out) in module_map.items():
        ckpt = out / "model.pt"
        if ckpt.exists():
            print(f"Loading {MODELS[key]['label']} …")
            models[key] = load_model(mod, ckpt, device)
        else:
            print(f"Skipping {MODELS[key]['label']} (no checkpoint at {ckpt})")

    if not models:
        raise RuntimeError("No model checkpoints found.")

    # ── Inference ────────────────────────────────────────────────────────────
    infer_fns = {"base":      _infer_base,
                 "hurdle":    _infer_hurdle,
                 "hurdle_v2": _infer_hurdle,
                 "hurdle_v3": _infer_hurdle}
    results = {}
    for key, model in models.items():
        print(f"Inference — {MODELS[key]['label']} …")
        results[key] = run_inference(infer_fns[key], model, data,
                                     device, args.batch_size)

    # ── Training histories ───────────────────────────────────────────────────
    histories = {}
    for key, (_, out) in module_map.items():
        if key not in models: continue
        hist_f = out / "training_history.csv"
        histories[key] = pd.read_csv(hist_f) if hist_f.exists() else None

    # ── Summary + figures ────────────────────────────────────────────────────
    print_summary(results, data)

    print("Plotting comparison figure …")
    plot_comparison(results, data, histories, FIG_COMPARE)

    print("Plotting UMAP figure …")
    plot_umaps(results, data["metadata"], FIG_UMAP)

    print("Done.")


if __name__ == "__main__":
    main()

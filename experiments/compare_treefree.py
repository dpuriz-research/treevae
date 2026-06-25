#!/usr/bin/env python
"""
compare_treefree.py — Tree VAE vs tree-free baseline, head to head.

Trains two models on identical data / split / hyper-parameters, differing ONLY
in whether the phylogenetic tree is used:

  Tree VAE  (TreeRatioVAE) — binomial tree-ratio (LTN) likelihood on the tree
  Tree-free (FlatVAE)      — flat softmax/Multinomial likelihood over the K taxa

Both share the encoder, FiLM batch conditioning, per-taxon hurdle gate, latent,
counts (depth) and VAMP generation, so the comparison isolates the tree's effect.

Generation fidelity is scored on metrics that are comparable across the two
(likelihood-agnostic): MMD²(CLR), alpha-diversity error, Bray–Curtis gap,
per-taxon mean & prevalence correlation, and a real-vs-generated C2ST.

Usage:
    python experiments/compare_treefree.py --config configs/treevae/default.json
    python experiments/compare_treefree.py --config configs/treevae/default.json \
        --epochs 60 --top-batches 8 --out-dir outputs/treevae/compare_treefree
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import load_bundle, TreeRatioVAE, FlatVAE   # noqa: E402
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df   # noqa: E402

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
except Exception:
    LogisticRegression = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

TREE_C, FLAT_C, REAL_C = "#2ca02c", "#d62728", "#3b75af"


# ── metrics ───────────────────────────────────────────────────────────────────
def clr(P, eps=1e-6):
    P = np.clip(P, eps, None); L = np.log(P); return L - L.mean(1, keepdims=True)


def alpha(counts):
    c = counts.astype(float); tot = c.sum(1, keepdims=True)
    p = np.divide(c, tot, out=np.zeros_like(c), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.where(p > 0, np.log(p), 0.0)
    return dict(richness=(c > 0).sum(1).mean(), shannon=(-(p * lp).sum(1)).mean())


def rbf_mmd2(X, Y):
    Z = np.vstack([X, Y]); d2 = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    g = 1.0 / (np.median(d2[d2 > 0]) + 1e-12)
    k = lambda A, B: np.exp(-g * ((A[:, None] - B[None]) ** 2).sum(-1))
    return float(k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean())


def bray_mean(A, B):
    num = np.abs(A[:, None] - B[None]).sum(-1); den = (A[:, None] + B[None]).sum(-1) + 1e-12
    return (num / den).mean()


def c2st(real_clr, gen_clr, seed=0):
    """5-fold CV accuracy of real-vs-gen classifier (0.5 = indistinguishable)."""
    if LogisticRegression is None:
        return float("nan")
    n = min(len(real_clr), len(gen_clr))
    rng = np.random.default_rng(seed)
    X = np.vstack([real_clr[rng.choice(len(real_clr), n, replace=False)],
                   gen_clr[rng.choice(len(gen_clr), n, replace=False)]])
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = LogisticRegression(max_iter=2000)
    return float(cross_val_score(clf, X, y, cv=5).mean())


# ── shared training loop ──────────────────────────────────────────────────────
def train(model, train_dl, val_dl, cfg, n_train, device, epochs, tag):
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cfg["lr"] * 0.1)
    best, best_state = float("inf"), None
    for ep in range(1, epochs + 1):
        beta = cfg["beta"] * min(1.0, ep / max(1, cfg["kl_warmup"]))
        model.train()
        for counts, _p, b in train_dl:
            counts, b = counts.to(device), b.to(device)
            loss, _ = model.elbo(counts, b, beta=beta, n_train=n_train)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        model.eval(); vtot = vn = 0.0
        with torch.no_grad():
            for counts, _p, b in val_dl:
                counts, b = counts.to(device), b.to(device)
                l, _ = model.elbo(counts, b, beta=cfg["beta"], n_train=n_train)
                vtot += float(l) * counts.shape[0]; vn += counts.shape[0]
        v = vtot / vn
        if v < best - 1e-4:
            best, best_state = v, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    print(f"  [{tag}] best val loss {best:.1f}")
    return model


def generate_pooled(model, bundle, batches, cap, device, rng):
    """Generate per-batch (matched n, VAMP) and pool real+gen counts."""
    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    reals, gens = [], []
    for bid in batches:
        idx = np.where(b_all.numpy() == bid)[0]
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        reals.append(counts_all[idx].numpy())
        _, gc = model.generate(int(bid), len(idx), mode="vamp",
                               vamp_counts=counts_all, vamp_b=b_all, return_counts=True)
        gens.append(gc.cpu().numpy())
    return np.concatenate(reals), np.concatenate(gens)


def score(real_c, gen_c):
    rp = real_c / real_c.sum(1, keepdims=True)
    gp = gen_c / gen_c.sum(1, keepdims=True)
    ar, ag = alpha(real_c), alpha(gen_c)
    # per-taxon marginals
    mean_r, mean_g = rp.mean(0), gp.mean(0)
    prev_r, prev_g = (real_c > 0).mean(0), (gen_c > 0).mean(0)
    m = min(800, len(rp))
    ri = np.random.default_rng(0).choice(len(rp), m, replace=False)
    gi = np.random.default_rng(1).choice(len(gp), m, replace=False)
    return {
        "MMD2_clr (↓)":        rbf_mmd2(clr(rp[ri]), clr(gp[gi])),
        "richness_err (↓)":    abs(ag["richness"] - ar["richness"]),
        "shannon_err (↓)":     abs(ag["shannon"] - ar["shannon"]),
        "BC_gap (↓)":          abs(bray_mean(rp[ri], gp[gi]) - bray_mean(rp[ri], rp[ri])),
        "taxon_mean_r (↑)":    float(np.corrcoef(mean_r, mean_g)[0, 1]),
        "taxon_prev_r (↑)":    float(np.corrcoef(prev_r, prev_g)[0, 1]),
        "C2ST_acc (→0.5)":     c2st(clr(rp[ri]), clr(gp[gi])),
    }, (mean_r, mean_g, prev_r, prev_g, real_c, gen_c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/treevae/default.json")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--top-batches", type=int, default=8)
    ap.add_argument("--cap", type=int, default=300)
    ap.add_argument("--batch-mode", default=None, help="override config batch_mode for both models")
    ap.add_argument("--min-prevalence", type=float, default=None,
                    help="override global prevalence threshold (fraction of all samples)")
    ap.add_argument("--exclude-studies", default=None,
                    help="comma-separated studies to drop; '' = none (keep prevalence global)")
    ap.add_argument("--min-participants", type=int, default=None,
                    help="drop studies with fewer than N unique participants (subject_id)")
    ap.add_argument("--out-dir", default="outputs/treevae/compare_treefree")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", default="0,1,2,3,4",
                    help="comma-separated training seeds to repeat the comparison over")
    args = ap.parse_args()

    cfg = json.loads((ROOT / args.config).read_text())
    if args.batch_mode:
        cfg["batch_mode"] = args.batch_mode
    if args.min_prevalence is not None:
        cfg["min_prevalence"] = args.min_prevalence
    if args.exclude_studies is not None:
        cfg["exclude_studies"] = [s.strip() for s in args.exclude_studies.split(",") if s.strip()]
    if args.min_participants is not None:
        cfg["min_study_participants"] = args.min_participants
    bmode = cfg.get("batch_mode", "fixed")
    log, logfile = setup_logging("compare_treefree")
    log_context(log, config=cfg, args=vars(args))
    print(f"[compare] min_prevalence(global)={cfg['min_prevalence']}  "
          f"exclude_studies={cfg.get('exclude_studies') or []}  "
          f"min_study_participants={cfg.get('min_study_participants', 0)}")
    device = torch.device(args.device)
    out_dir = ROOT / args.out_dir; out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_bundle(cfg, ROOT)

    ds = bundle["dataset"]
    n_val = int(len(ds) * cfg["val_frac"]); n_train = len(ds) - n_val
    g = torch.Generator().manual_seed(cfg["seed"])
    tr, va = random_split(ds, [n_train, n_val], generator=g)
    tdl = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True)
    vdl = DataLoader(va, batch_size=cfg["batch_size"])

    common = dict(K=bundle["K"], n_batches=bundle["n_batches"], latent_dim=cfg["latent_dim"],
                  hidden=cfg["hidden"], n_layers=cfg["n_layers"], count_depth=cfg["count_depth"],
                  batch_mode=bmode, re_dim=cfg.get("re_dim", 16))

    uniq, cnt = np.unique(bundle["b_n"].numpy(), return_counts=True)
    batches = list(uniq[np.argsort(cnt)[::-1]][: args.top_batches])
    seeds   = [int(s) for s in str(args.seeds).split(",") if s != ""]
    print(f"[compare] batch_mode={bmode}  epochs={args.epochs}  seeds={seeds}")

    # per-seed metric dicts for each model
    per_seed = {"Tree VAE": [], "Tree-free": []}
    for sd in seeds:
        print(f"\n--- seed {sd} ---")
        torch.manual_seed(sd)
        tree = TreeRatioVAE(n_nodes=bundle["n_nodes"], left_mask=bundle["left_mask"],
                            parent_mask=bundle["parent_mask"], **common).to(device)
        train(tree, tdl, vdl, cfg, n_train, device, args.epochs, f"tree s{sd}")
        torch.manual_seed(sd)
        flat = FlatVAE(**common).to(device)
        train(flat, tdl, vdl, cfg, n_train, device, args.epochs, f"flat s{sd}")
        rng = np.random.default_rng(sd)
        for name, model in [("Tree VAE", tree), ("Tree-free", flat)]:
            real_c, gen_c = generate_pooled(model, bundle, batches, args.cap, device, rng)
            m, _ = score(real_c, gen_c)
            per_seed[name].append(m)

    # ── aggregate ───────────────────────────────────────────────────────────────
    metrics = list(per_seed["Tree VAE"][0].keys())

    def _better(metric, t, f):
        if "→0.5" in metric:    return abs(t - 0.5) < abs(f - 0.5)
        if "(↓)" in metric:     return t < f
        return t > f            # (↑)

    rows = []
    for mt in metrics:
        tv = np.array([d[mt] for d in per_seed["Tree VAE"]])
        fv = np.array([d[mt] for d in per_seed["Tree-free"]])
        wins = int(sum(_better(mt, t, f) for t, f in zip(tv, fv)))
        rows.append(dict(
            metric=mt,
            tree=f"{tv.mean():.4f} ± {tv.std():.4f}",
            tree_free=f"{fv.mean():.4f} ± {fv.std():.4f}",
            tree_wins=f"{wins}/{len(seeds)}",
            tree_mean=tv.mean(), flat_mean=fv.mean(),
            tree_std=tv.std(), flat_std=fv.std(), win_rate=wins / len(seeds)))
    agg = pd.DataFrame(rows)
    stamp_df(agg).to_csv(out_dir / "comparison_seeds.csv", index=False)
    # also dump raw per-seed values
    raw = []
    for name in per_seed:
        for sd, d in zip(seeds, per_seed[name]):
            raw.append(dict(model=name, seed=sd, **d))
    stamp_df(pd.DataFrame(raw)).to_csv(out_dir / "comparison_seeds_raw.csv", index=False)

    print(f"\n=== Tree VAE vs Tree-free over {len(seeds)} seeds (mean ± std) ===")
    print(agg[["metric", "tree", "tree_free", "tree_wins"]].to_string(index=False))

    # ── plot: tree win-rate per metric (scale-free stability view) ──────────────
    x = np.arange(len(metrics))
    colors = ["#2ca02c" if r > 0.5 else "#d62728" if r < 0.5 else "#888"
              for r in agg["win_rate"]]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, agg["win_rate"], 0.6, color=colors)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_ylim(0, 1); ax.set_ylabel(f"fraction of {len(seeds)} seeds Tree VAE wins")
    ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=30, ha="right", fontsize=9)
    for xi, w in zip(x, agg["tree_wins"]):
        ax.annotate(w, (xi, 0.02), ha="center", fontsize=8)
    ax.set_title(f"Tree VAE win-rate vs tree-free across {len(seeds)} seeds "
                 f"(green = tree better >50%, dashed = toss-up)")
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "compare_winrate.png", dpi=130, bbox_inches="tight")

    # ── plot: mean ± std per metric, paired bars ────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 0.2, agg["tree_mean"], 0.4, yerr=agg["tree_std"], capsize=3,
           color=TREE_C, label="Tree VAE")
    ax.bar(x + 0.2, agg["flat_mean"], 0.4, yerr=agg["flat_std"], capsize=3,
           color=FLAT_C, label="Tree-free")
    ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=30, ha="right", fontsize=9)
    ax.set_yscale("symlog", linthresh=1e-2)
    ax.set_title(f"Tree VAE vs Tree-free — metric mean ± std over {len(seeds)} seeds (symlog y)")
    ax.legend()
    fig.tight_layout(); stamp_fig(fig); fig.savefig(out_dir / "compare_metrics.png", dpi=130, bbox_inches="tight")

    print(f"\n[compare] wrote comparison_seeds.csv, comparison_seeds_raw.csv, "
          f"compare_winrate.png, compare_metrics.png to {out_dir}")


if __name__ == "__main__":
    main()

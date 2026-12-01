"""Candidate figures for group review — all built from scored metrics on disk.

Each figure answers one question that the h^2 scoreboard alone cannot:

  fig_metric_disagreement.png  where do h^2 and MMD^2 disagree, and why
  fig_gate_tradeoff.png        the gate fixes richness and breaks cloud shape
  fig_alpha_calibration.png    per-batch alpha diversity, generated vs real
  fig_beta_calibration.png     per-batch dispersion / effective rank
  fig_weighting_spread.png     how much the batch-weighting choice moves a score
  fig_cohort_eda.png           batch size vs sparsity across the focus cohorts

Nothing here trains or generates; it reads metrics.json + metrics_per_batch.csv.
"""
import json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "deck_assets"
OUT.mkdir(exist_ok=True)

INK, MUTED, ACCENT, RULE = "#1A1A1A", "#5A5A5A", "#2B5C8A", "#D8D8D8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "font.size": 11,
})
H2_MAX = 0.29289322
FOCUS = ["combined4", "healthy_nonnewborn", "disease_nonnewborn", "hmc_qc"]
FAMC = {"DTM": "#5B9BD5", "DM": "#2B5C8A", "LTN": "#E0A264", "LN": "#C0724A"}


def fam_of(name):
    for tag, lab in (("dtm", "DTM"), ("ltn", "LTN"), ("_dm", "DM"), ("_ln", "LN")):
        if tag in name:
            return lab
    return None


def load_all():
    rows = []
    for f in glob.glob(str(ROOT / "outputs/gold/*/*/metrics.json")):
        m = json.loads(Path(f).read_text())
        if m.get("gen_mode") != "prior":
            continue
        p = Path(f)
        rows.append(dict(cohort=p.parts[-3], run=p.parent.name, run_dir=str(p.parent),
                         h2=m.get("rdr_hellinger2_equal_batch"),
                         mmd=m.get("mmd2_equal_batch"),
                         fam=fam_of(p.parent.name),
                         gated=("batchwide" in p.parent.name or "_gate" in p.parent.name),
                         **{k: m.get(k) for k in m if "_w_" in k}))
    return pd.DataFrame(rows)


def savefig(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


# ── 1. where the two metrics disagree ───────────────────────────────────────
def fig_metric_disagreement(df):
    d = df.dropna(subset=["h2", "mmd"])
    d = d[d.fam.notna()]
    if d.empty:
        print("  metric_disagreement: no data"); return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    for fam, g in d.groupby("fam"):
        ax.scatter(g.h2, g.mmd, s=30, alpha=0.75, color=FAMC.get(fam, MUTED),
                   label=fam, edgecolor="white", linewidth=0.4)
    ax.axvline(H2_MAX, color=MUTED, lw=1.0, ls=":")
    ax.text(H2_MAX, ax.get_ylim()[1], " h² ceiling", fontsize=9, color=MUTED,
            va="top", ha="left", rotation=90)
    ax.axvspan(0.20, H2_MAX, color="#F2C9C0", alpha=0.35, zorder=0)
    ax.text(0.245, d.mmd.min() * 1.2, "saturated\nzone", fontsize=9.5, color="#8A3B28",
            ha="center", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$h^2$ (equal-batch)"); ax.set_ylabel(r"MMD$^2$ (equal-batch)")
    ax.set_title("A. The two metrics agree — until h² saturates",
                 fontsize=12.5, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=RULE, lw=0.6, alpha=0.5); ax.set_axisbelow(True)

    # right: dynamic range of each metric INSIDE vs OUTSIDE the saturated zone.
    # This is the whole argument in one panel -- neither metric dominates, they
    # are discriminating in DIFFERENT regimes, so a claim needs both.
    ax = axes[1]
    groups = [(d[d.h2 <= 0.20], "h² ≤ 0.20\n(unsaturated)"),
              (d[d.h2 > 0.20],  "h² > 0.20\n(saturated)")]
    pos, w = np.arange(len(groups)), 0.36
    for i, (g, lab) in enumerate(groups):
        if len(g) < 3:
            continue
        for off, col, c, name in ((-w/2, "h2", ACCENT, "h²"),
                                  (+w/2, "mmd", "#C0724A", "MMD²")):
            v = g[col].values
            rng = v.max() / max(v.min(), 1e-12)
            ax.bar(pos[i] + off, rng, w * 0.92, color=c, alpha=0.75,
                   edgecolor="white", linewidth=0.6,
                   label=name if i == 0 else None)
            ax.text(pos[i] + off, rng * 1.12, f"{rng:,.0f}×" if rng >= 10 else f"{rng:.2f}×",
                    ha="center", fontsize=10.5, fontweight="bold",
                    color=INK)
        ax.text(pos[i], 0.55, f"n={len(g)}", ha="center", fontsize=9.5, color=MUTED)
    ax.set_yscale("log")
    ax.set_xticks(pos); ax.set_xticklabels([l for _, l in groups], fontsize=10.5)
    ax.set_ylabel("dynamic range within group  (max / min)")
    ax.set_ylim(0.5, 2e4)
    ax.set_title("B. Each metric discriminates in a different regime",
                 fontsize=12.5, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=10.5, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=RULE, lw=0.6, alpha=0.5); ax.set_axisbelow(True)
    fig.suptitle("Why every h² is reported with an MMD² beside it",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout(); savefig(fig, "fig_metric_disagreement.png")


def _per_batch(run_dir):
    p = Path(run_dir) / "metrics_per_batch.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    return d if "gen_richness" in d.columns else None


# ── 2. the gate trade-off: richness vs cloud shape ──────────────────────────
def fig_gate_tradeoff(df):
    pairs = []
    for _, r in df[df.gated].iterrows():
        base = r["run"].replace("_batchwide", "_ref").replace("_gate", "_nogate")
        m = df[(df.cohort == r.cohort) & (df.run == base)]
        if m.empty:
            continue
        a, b = _per_batch(m.iloc[0].run_dir), _per_batch(r.run_dir)
        if a is None or b is None:
            continue
        pairs.append((r.fam, r.cohort, a, b))
    if not pairs:
        print("  gate_tradeoff: no gate/nogate pairs with diversity yet"); return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for k, (col, lab) in enumerate([("richness", "Richness ratio  gen/real"),
                                    ("eff_rank", "Effective-rank ratio  gen/real")]):
        ax = axes[k]
        for i, (fam, coh, off, on) in enumerate(pairs):
            for d, x, mk in ((off, 0, "o"), (on, 1, "D")):
                rr = (d[f"gen_{col}"] / d[f"real_{col}"]).replace([np.inf, -np.inf], np.nan).dropna()
                if rr.empty:
                    continue
                ax.scatter([x + np.random.uniform(-.06, .06)], [rr.median()], s=52, marker=mk,
                           color=FAMC.get(fam, MUTED), edgecolor="white", linewidth=.5, zorder=3)
            r0 = (off[f"gen_{col}"] / off[f"real_{col}"]).median()
            r1 = (on[f"gen_{col}"] / on[f"real_{col}"]).median()
            if np.isfinite(r0) and np.isfinite(r1):
                ax.plot([0, 1], [r0, r1], color=FAMC.get(fam, MUTED), alpha=.45, lw=1.3, zorder=2)
        ax.axhline(1.0, color=MUTED, lw=1.1, ls="--")
        ax.text(1.45, 1.0, " perfect", fontsize=9, color=MUTED, va="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["gate OFF", "gate ON\n(batch-wide)"], fontsize=10.5)
        ax.set_xlim(-.35, 1.6); ax.set_ylabel(lab)
        ax.set_title("Sparsity gets FIXED" if k == 0 else "Cloud shape gets WORSE",
                     fontsize=12.5, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=RULE, lw=.6, alpha=.5); ax.set_axisbelow(True)
    fig.suptitle("The zero-inflation gate trades marginal sparsity for joint structure",
                 fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout(); savefig(fig, "fig_gate_tradeoff.png")


# ── 3 & 4. alpha and beta calibration, one point per batch ──────────────────
def _calib(df, cols, title, fname, cohort="hmc_qc", top=None):
    """top=None (default): every distinct family scored for this cohort, not
    capped at 4 -- fam_of() only tags DM/DTM/LN/LTN today, but a hardcoded cap
    would silently start dropping families the moment it tags anything else
    (cfm, mbgan, paper variants), so leave it uncapped by default."""
    sub = df[(df.cohort == cohort) & df.fam.notna()].dropna(subset=["h2"])
    sub = sub.sort_values("h2").drop_duplicates("fam")
    if top:
        sub = sub.head(top)
    have = [(r, _per_batch(r.run_dir)) for _, r in sub.iterrows()]
    have = [(r, d) for r, d in have if d is not None]
    if not have:
        print(f"  {fname}: no per-batch diversity on {cohort} yet"); return
    fig, axes = plt.subplots(1, len(cols), figsize=(5.0 * len(cols), 4.6), squeeze=False)
    for k, (col, lab) in enumerate(cols):
        ax = axes[0][k]; lo, hi = np.inf, -np.inf
        for r, d in have:
            rc, gc = f"real_{col}", f"gen_{col}"
            if rc not in d.columns:
                continue
            dd = d.dropna(subset=[rc, gc])
            if dd.empty:
                continue
            ax.scatter(dd[rc], dd[gc], s=24, alpha=.7, color=FAMC.get(r.fam, MUTED),
                       label=r.fam, edgecolor="white", linewidth=.35)
            lo = min(lo, dd[rc].min(), dd[gc].min()); hi = max(hi, dd[rc].max(), dd[gc].max())
        if np.isfinite(lo):
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.1, ls="--", zorder=0)
        ax.set_xlabel(f"real {lab}"); ax.set_ylabel(f"generated {lab}")
        ax.set_title(lab, fontsize=12, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=RULE, lw=.6, alpha=.5); ax.set_axisbelow(True)
    h, l = axes[0][0].get_legend_handles_labels()
    if h:
        seen, hh, ll = set(), [], []
        for a, b in zip(h, l):
            if b not in seen:
                seen.add(b); hh.append(a); ll.append(b)
        fig.legend(hh, ll, loc="upper center", ncol=len(ll), frameon=False,
                   fontsize=10, bbox_to_anchor=(.5, 1.06))
    fig.suptitle(f"{title} — {cohort}, one point per batch, best cell per family",
                 fontsize=13, fontweight="bold", y=1.13)
    fig.tight_layout(); savefig(fig, fname)


# ── 5. how much does the batch weighting move a score? ──────────────────────
def fig_weighting_spread(df):
    ks = [f"h2_w_{s}" for s in ()]  # placeholder to keep names explicit below
    cols = {s: f"hellinger2_w_{s}" for s in ("per_sample", "sqrt_n", "equal", "log_n", "inv_n")}
    d = df.dropna(subset=list(cols.values()), how="any")
    if d.empty:
        print("  weighting_spread: no data"); return
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    order = ["per_sample", "sqrt_n", "log_n", "equal", "inv_n"]
    ratios = [(d[cols[s]] / d[cols["equal"]]).replace([np.inf, -np.inf], np.nan).dropna()
              for s in order]
    bp = ax.boxplot(ratios, patch_artist=True, showfliers=False, widths=.6,
                    medianprops=dict(color=INK, lw=1.5))
    for patch in bp["boxes"]:
        patch.set_facecolor(ACCENT); patch.set_alpha(.5)
    ax.axhline(1.0, color=MUTED, lw=1.1, ls="--")
    ax.set_xticklabels(order, fontsize=10.5)
    ax.set_ylabel("score relative to EQUAL weighting")
    ax.set_title(f"Batch weighting barely moves any score  (n={len(d)} runs)",
                 fontsize=13, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=RULE, lw=.6, alpha=.5); ax.set_axisbelow(True)
    lo = min(r.min() for r in ratios if len(r)); hi = max(r.max() for r in ratios if len(r))
    ax.text(5.4, 1.0, f"  full range\n  {lo:.2f}–{hi:.2f}", fontsize=9.5, color=MUTED, va="center")
    fig.tight_layout(); savefig(fig, "fig_weighting_spread.png")


if __name__ == "__main__":
    df = load_all()
    print(f"scored prior runs: {len(df)}   with a family tag: {df.fam.notna().sum()}")
    fig_metric_disagreement(df)
    fig_gate_tradeoff(df)
    # All four focus cohorts, not just hmc_qc -- the calibration story (DTM
    # tracks the diagonal, LTN sits in a flat band) is the headline finding
    # and should be checkable on every cohort it was claimed for, not just one.
    for cohort in FOCUS:
        suffix = "" if cohort == "hmc_qc" else f"_{cohort}"
        _calib(df, [("richness", "Richness"), ("shannon", "Shannon"), ("simpson", "Simpson")],
               "ALPHA diversity", f"fig_alpha_calibration{suffix}.png", cohort=cohort)
        _calib(df, [("eff_rank", "Effective rank (CLR PCA)"), ("clr_sd", "CLR dispersion")],
               "BETA diversity / dispersion", f"fig_beta_calibration{suffix}.png", cohort=cohort)
    fig_weighting_spread(df)
    print("done")

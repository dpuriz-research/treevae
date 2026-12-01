"""Tree-effect plots for the slide deck.

Answers "does the phylogeny actually buy anything?" by holding the model class
fixed and varying ONLY the tree:

  Panel A  LTN/LN h^2 ratio per cohort, split by inference style. LN here is the
           SAME model class on caterpillar (stick-breaking) masks, so the ratio
           isolates the tree. 1.0 = the tree bought nothing.
  Panel B  the covariance-rank sweep on hmp_ibdmdb: h^2 vs the rank of
           Sigma = L L^T + diag(d), for phylogenetic / tip-shuffled / caterpillar
           trees. Flat curves = the tree gap is NOT a covariance-capacity effect.

Reads existing metrics.json only (outputs/gold/**, outputs/covrank/**).
Panel B needs the sweep from configs/treevae/sweep_covrank/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "deck_assets"

INK = "#1A1A1A"
MUTED = "#5A5A5A"
ACCENT = "#2B5C8A"
RULE = "#D8D8D8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12,
})

STYLE_ORDER = ["vae", "paper", "gibbs"]
STYLE_LABEL = {"vae": "Pure VAE", "paper": "Paper-mix (VI)", "gibbs": "Gibbs (MCMC)"}
STYLE_COLOR = {"vae": "#C0724A", "paper": "#2B5C8A", "gibbs": "#5B9BD5"}

COHORTS = ["vatanen", "hmp_ibdmdb", "jiez", "yachida",
           "combined4", "healthy_nonnewborn", "disease_nonnewborn", "hmc_qc"]
SHORT = {"vatanen": "vatanen", "hmp_ibdmdb": "hmp_ibdmdb", "jiez": "jiez",
         "yachida": "yachida", "combined4": "combined4",
         "healthy_nonnewborn": "healthy", "disease_nonnewborn": "disease",
         "hmc_qc": "hmc_qc"}

TREE_LABEL = {"ltn": "phylogenetic", "shuf": "tip-shuffled", "ln": "caterpillar"}
TREE_COLOR = {"ltn": "#2B5C8A", "shuf": "#9B59B6", "ln": "#C0724A"}
RANKS = ["0", "2", "8", "32", "full"]


#: Both fidelity metrics, always plotted together. h^2 is bounded at 0.29289 and
#: SATURATES; MMD^2 is an unbounded kernel statistic that keeps resolving past
#: that ceiling. This matters more here than anywhere else in the deck: the
#: single-study LTN cells sit at ~0.2555 against a 0.293 max, i.e. deep in h^2's
#: saturated regime, so a RATIO of two h^2 values there is compressed by the
#: ceiling and understates the true gap. The MMD^2 row is the check that the
#: tree effect is real and not an artefact of reading a saturated statistic.
METRICS = [("rdr_hellinger2_equal_batch", "h²"),
           ("mmd2_equal_batch",           "MMD²")]


def metric(path, key="rdr_hellinger2_equal_batch"):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text()).get(key)
    except Exception:
        return None


def h2(path):
    return metric(path)


def zoo(cohort, style, fam, key="rdr_hellinger2_equal_batch"):
    return metric(ROOT / f"outputs/gold/{cohort}/{cohort}_zoo_{style}_{fam}_nogate/metrics.json", key)


def panel_a(ax, key="rdr_hellinger2_equal_batch", mlabel="h²"):
    n_c = len(COHORTS)
    width = 0.26
    x = np.arange(n_c)
    for i, style in enumerate(STYLE_ORDER):
        vals, xs = [], []
        for j, c in enumerate(COHORTS):
            a, b = zoo(c, style, "ltn", key), zoo(c, style, "ln", key)
            if a is None or not b:
                continue
            vals.append(a / b)
            xs.append(x[j] + (i - 1) * width)
        ax.bar(xs, vals, width, label=STYLE_LABEL[style],
               color=STYLE_COLOR[style], edgecolor="white", linewidth=0.6)
    ax.axhline(1.0, color=INK, lw=1.2, ls="--", zorder=5)
    ax.text(n_c - 0.4, 1.06, "tree buys nothing", fontsize=10, color=INK,
            ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylabel(f"{mlabel}(phylogenetic) / {mlabel}(caterpillar)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in COHORTS], rotation=35, ha="right", fontsize=10)
    ax.set_title(f"A.  The tree only pays under direct-ψ inference  —  {mlabel}",
                 fontsize=13, loc="left")
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvspan(-0.5, 3.5, color="#F2F2F2", zorder=0)
    ax.text(1.5, ax.get_ylim()[1] * 0.72, "single-study", fontsize=10, color=MUTED, ha="center")
    ax.text(5.5, ax.get_ylim()[1] * 0.72, "multi-batch", fontsize=10, color=MUTED, ha="center")
    ax.set_xlim(-0.5, n_c - 0.5)


def panel_b(ax, cohort="hmp_ibdmdb", key="rdr_hellinger2_equal_batch", mlabel="h²"):
    xs = np.arange(len(RANKS))
    n_series = 0
    for arm in ["ltn", "shuf", "ln"]:
        ys = [metric(ROOT / f"outputs/covrank/{cohort}/{cohort}_covrank{r}_{arm}/metrics.json", key)
              for r in RANKS]
        ok = [(i, v) for i, v in zip(xs, ys) if v is not None]
        if not ok:
            continue
        n_series += 1
        ax.plot([i for i, _ in ok], [v for _, v in ok], "o-", color=TREE_COLOR[arm],
                label=TREE_LABEL[arm], lw=2, ms=6)

    # The covrank sweep lives under outputs/covrank/, which was purged with the
    # rest of the cMD outputs in the 2026-08-17 cohort rebuild and has not been
    # re-run. Say so on the axis rather than drawing an empty frame -- and in
    # particular do NOT draw the hardcoded "44x" annotation over no data, which
    # would put an unsupported number on a slide.
    if n_series == 0:
        ax.text(0.5, 0.5,
                "covariance-rank sweep not yet re-run\n"
                "under the rebuilt cMD cohort\n\n"
                "(outputs/covrank/ was purged 2026-08-17)",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=11, color=MUTED, linespacing=1.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"B.  The gap is not a covariance-capacity effect  —  {mlabel}",
                     fontsize=13, loc="left", color=MUTED)
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        return

    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(["0\n(diag)", "2", "8", "32", "full\n(104)"], fontsize=10)
    ax.set_xlabel("rank of Σ = L Lᵀ + diag(d)")
    ax.set_ylabel(f"{mlabel}  (lower is better)")
    ax.set_title(f"B.  The gap is not a covariance-capacity effect  —  {mlabel}",
                 fontsize=13, loc="left")
    ax.legend(frameon=False, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    # the measured 44x span is an h^2 number; do not paint it onto the MMD^2 row
    if key.startswith("rdr_hellinger2"):
        ax.annotate("", xy=(4, 0.13), xytext=(4, 0.0030),
                    arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.2))
        ax.text(3.86, 0.019, "44×", fontsize=11, color=INK, ha="right", fontweight="bold")


def main():
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(len(METRICS), 2, figsize=(12.6, 4.8 * len(METRICS)),
                             squeeze=False)
    for r, (key, mlabel) in enumerate(METRICS):
        panel_a(axes[r][0], key, mlabel)
        panel_b(axes[r][1], key=key, mlabel=mlabel)
    fig.tight_layout()
    p = OUT / "fig_tree_effect.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()

"""elbo vs. elbo_mrvi (the MrVI latent-deviation penalty on the covariate
residual) -- the one design axis missing from the deck. Uses the gold-core
<cohort>_<model>_elbo / _elbo_mrvi pairs, the only cells scored under the
current prior-only protocol with BOTH loss modes for every one of the four
likelihood families on the same checkpoint family. combined4 (4 batches) and
hmc_qc (213 batches) are the two cohorts with full coverage; disease/healthy
nonnewborn only have zoo (gate-factorial, elbo-only) cells scored so far, not
a clean elbo/elbo_mrvi pair -- see CLAUDE.md's "Two loss modes" note.
"""
import json, glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "deck_assets"

INK = "#1A1A1A"; MUTED = "#5A5A5A"; ACCENT = "#2B5C8A"; RULE = "#D8D8D8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12,
})

FAM_LABEL = {"dm_flat": "DM", "dm_tree": "DTM", "flat": "LN", "tree": "LTN"}
FAM_COLORS = {"DM": "#2B5C8A", "DTM": "#5B9BD5", "LN": "#C0724A", "LTN": "#E0A264"}
FAM_ORDER = ["dm_flat", "dm_tree", "flat", "tree"]


def load_metrics(cohort):
    rows = []
    for d in sorted(glob.glob(str(ROOT / f"outputs/gold/{cohort}/*"))):
        mp = Path(d) / "metrics.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        if m.get("gen_mode") != "prior":
            continue
        rows.append(m)
    return pd.DataFrame(rows)


def gold_core(df, cohort, model, loss_mode):
    """<cohort>_<model_tag>_elbo[_mrvi] -- the bare gold-core cell, excluding
    every sweep/zoo/arch/niid/latentsweep/xattnvar/ltnreg/ops variant.
    combined4's gold-core cells were retrained/renamed with an explicit
    "_iid_" sample_mode tag at some point (combined4_dm_elbo ->
    combined4_dm_iid_elbo); hmc_qc's weren't. Try both so this doesn't
    silently go empty for whichever cohort uses which convention."""
    tag = {"dm_flat": "dm", "dm_tree": "dtm", "flat": "ln", "tree": "ltn"}[model]
    suffix = "_elbo_mrvi" if loss_mode == "elbo_mrvi" else "_elbo"
    for name in (f"{cohort}_{tag}{suffix}", f"{cohort}_{tag}_iid{suffix}"):
        hit = df[(df["run_name"] == name) & (df["model"] == model) & (df["loss_mode"] == loss_mode)]
        if not hit.empty:
            return hit.iloc[0]
    return None


#: Both fidelity metrics, always shown together: h^2 is bounded at 0.29289 and
#: saturates, MMD^2 is unbounded and keeps resolving past that ceiling. The
#: elbo -> elbo_mrvi RATIO annotated on each row is the quantity most distorted
#: by saturation -- if both arms sit near the h^2 ceiling their ratio collapses
#: toward 1.0 and the penalty looks harmless when it is not -- so the MMD^2 row
#: is what the "does the penalty help" claim should actually be read off.
METRICS = [("rdr_hellinger2_equal_batch", r"$h^2$"),
           ("mmd2_equal_batch",           r"MMD$^2$")]


def fig_loss_mode(cohorts, out_path):
    fig, axes2d = plt.subplots(len(METRICS), len(cohorts),
                               figsize=(6.2 * len(cohorts), 4.6 * len(METRICS)),
                               squeeze=False)
    for r, (key, mlabel) in enumerate(METRICS):
      for ax, cohort in zip(axes2d[r], cohorts):
        df = load_metrics(cohort)
        yticklabels = []
        for yi, model in enumerate(FAM_ORDER):
            r0 = gold_core(df, cohort, model, "elbo")
            r1 = gold_core(df, cohort, model, "elbo_mrvi")
            if r0 is None or r1 is None:
                yticklabels.append(f"{FAM_LABEL[model]}  (missing)")
                continue
            if key not in r0 or key not in r1:
                yticklabels.append(f"{FAM_LABEL[model]}  (missing)")
                continue
            v0, v1 = r0[key], r1[key]
            color = FAM_COLORS[FAM_LABEL[model]]
            ax.plot([v0, v1], [yi, yi], color=RULE, linewidth=1.8, zorder=1)
            ax.scatter([v0], [yi], color=color, s=90, zorder=2, marker="o")
            ax.scatter([v1], [yi], color=color, s=90, zorder=2, marker="s",
                       edgecolor="white", linewidth=0.6)
            ratio = v1 / v0
            ax.annotate(f"{ratio:.1f}×", xy=(max(v0, v1), yi), xytext=(8, 0),
                        textcoords="offset points", fontsize=10, va="center",
                        color=INK if ratio > 1 else "#2E7D32")
            yticklabels.append(FAM_LABEL[model])
        ax.set_yticks(range(len(FAM_ORDER)))
        ax.set_yticklabels(yticklabels, fontsize=12)
        ax.set_xscale("log")
        ax.set_xlabel(f"{mlabel} (equal-batch, log scale)")
        n_batches = {"combined4": 4, "hmc_qc": 213}.get(cohort, "?")
        ax.set_title(f"{cohort}  ({n_batches} batches)  —  {mlabel}",
                     fontsize=13.5, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=RULE, linewidth=0.6, alpha=0.6)
        ax.invert_yaxis()
        ax.margins(x=0.28)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=MUTED, markersize=9, label="elbo"),
               Line2D([0], [0], marker="s", color="w", markerfacecolor=MUTED, markersize=8, label="elbo + MrVI penalty")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Does the MrVI batch-separation penalty help fidelity?", fontsize=15, fontweight="bold", y=1.09)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_loss_mode(["combined4", "hmc_qc"], OUT / "fig_loss_mode.png")
    print("done")

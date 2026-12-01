#!/usr/bin/env python
"""Figures for docs/slides.tex.  Writes PDFs into docs/deck_assets/fig/.

All inputs are real: docs/deck_assets/eda_2026-08-22/ (EDA computed on the
bundles) and outputs/**/metrics.json.  Nothing here is illustrative.

    python docs/make_figs.py
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
EDA  = ROOT / "docs/deck_assets/eda_2026-08-22"
NPY  = Path("/private/tmp/claude-501/-Users-dpuriz-Documents-genai"
            "/89730a1a-e5e2-41e4-af48-5a32ad0a1073/scratchpad/eda")
MET  = Path("/private/tmp/claude-501/-Users-dpuriz-Documents-genai"
            "/89730a1a-e5e2-41e4-af48-5a32ad0a1073/scratchpad/all_metrics.csv")
OUT  = ROOT / "docs/deck_assets/fig"; OUT.mkdir(parents=True, exist_ok=True)

# ── palette: dataviz reference instance, light mode, slots in fixed order ────
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"      # blue, orange, aqua
INK, SUB, GRID, MUTE = "#0b0b0b", "#52514e", "#e3e2df", "#b8b7b3"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": SUB, "axes.titlecolor": INK,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 8,
    "xtick.color": SUB, "ytick.color": SUB, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.grid": False, "legend.frameon": False, "legend.fontsize": 7.5,
})

def tidy(ax, xgrid=False, ygrid=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(length=2.5, width=0.7)
    if xgrid: ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    if ygrid: ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print("wrote", name)


# ── 1. probe: what reads out of raw CLR, grouped by kind ────────────────────
def fig_probe():
    d = pd.read_csv(EDA / "probe_healthy_extended.csv")
    order = ["technical", "population", "host"]
    col = {"technical": C2, "population": C1, "host": C3}
    d["kind"] = pd.Categorical(d["kind"], order, ordered=True)
    # technical at the top: sort descending, then plot bottom-up
    d = d.sort_values(["kind", "ratio"], ascending=[False, True])
    fig, ax = plt.subplots(figsize=(5.3, 2.9))
    y = np.arange(len(d))
    ax.barh(y, d["ratio"], color=[col[k] for k in d["kind"]], height=0.66)
    ax.axvline(1.0, color=MUTE, lw=1.0, ls=(0, (3, 2)), zorder=0)
    for yi, r in enumerate(d["ratio"]):
        ax.text(r + 0.10, yi, f"{r:.1f}\u00d7", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(d["target"])
    ax.set_xlim(0, 6.9); ax.set_ylim(-0.9, len(d) - 0.3)
    ax.set_xlabel("balanced accuracy / chance")
    ax.text(1.05, -0.80, "chance", fontsize=7, color=SUB, va="center")
    ax.set_title("What reads out of raw composition\nhealthy_nonnewborn \u00b7 7,620 samples \u00b7 36 studies \u00b7 all healthy",
                 fontsize=8.5, loc="left")
    h = [plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in order]
    ax.legend(h, ["technical", "population", "host phenotype"],
              loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3,
              handlelength=0.9, handleheight=0.9, columnspacing=1.4)
    tidy(ax, xgrid=True)
    save(fig, "probe")


# ── 2. sparsity: richness distribution + prevalence curve ───────────────────
def fig_sparsity():
    cmd = ["combined4", "healthy_nonnewborn", "disease_nonnewborn"]
    hmc = ["hmc_qc", "hmc_denovo"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.5))

    for name, c, lab in [("healthy_nonnewborn", C1, "cMD  healthy_nonnewborn"),
                         ("hmc_qc", C2, "HMC  hmc_qc")]:
        r = np.load(NPY / f"rich_{name}.npy")
        a.hist(r, bins=40, density=True, color=c, alpha=0.55, label=lab)
    a.set_xlabel("taxa detected per sample"); a.set_ylabel("density")
    a.set_yticks([]); a.legend(loc="upper right")
    a.set_title("Per-sample richness")
    tidy(a)

    for name, c, lab in [("healthy_nonnewborn", C1, "cMD  healthy_nonnewborn"),
                         ("hmc_qc", C2, "HMC  hmc_qc")]:
        p = np.sort(np.load(NPY / f"prev_{name}.npy"))[::-1]
        b.plot(np.arange(1, len(p) + 1) / len(p) * 100, p * 100, color=c, lw=2, label=lab)
    b.axhline(90, color=MUTE, lw=1.0, ls=(0, (3, 2)), zorder=0)
    b.text(2, 92, "prevalence 90%", fontsize=7, color=SUB)
    b.set_xlabel("taxa, ranked (% of $K$)"); b.set_ylabel("prevalence (%)")
    b.set_ylim(0, 103); b.set_title("No core microbiome")
    tidy(b, ygrid=True)
    save(fig, "sparsity")


# ── 3. per-batch spread: the batch effect in raw form ───────────────────────
def fig_batchspread():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.5),
                               gridspec_kw={"width_ratios": [1, 1.35]})

    single = [("vatanen", "VatanenT_2016"), ("hmp_ibdmdb", "HMP_2019_ibdmdb"),
              ("yachida", "YachidaS_2019"), ("jiez", "JieZ_2017")]
    vals = [np.load(NPY / f"rich_{k}.npy") for k, _ in single]
    bp = a.boxplot(vals, vert=False, widths=0.55, patch_artist=True,
                   showfliers=False, medianprops=dict(color="white", lw=1.4))
    for patch in bp["boxes"]:
        patch.set(facecolor=C1, edgecolor="none")
    for w in bp["whiskers"] + bp["caps"]:
        w.set(color=MUTE, lw=1.0)
    for i, v in enumerate(vals):
        a.text(v.mean() + 3, i + 1.32, f"mean {v.mean():.0f}", fontsize=7, color=SUB)
    a.set_yticks(range(1, 5)); a.set_yticklabels([n for _, n in single], fontsize=7)
    a.set_xlabel("taxa per sample")
    a.set_title("Four studies, same pipeline")
    tidy(a, xgrid=True)

    for name, c, lab in [("healthy_nonnewborn", C1, "healthy_nonnewborn  (36 studies)"),
                         ("hmc_qc", C2, "hmc_qc  (213 projects)")]:
        pb = pd.read_csv(EDA / f"perbatch_{name}.csv").sort_values("richness")
        x = np.linspace(0, 100, len(pb))
        b.plot(x, pb["richness"], color=c, lw=2, label=lab)
        b.scatter([0, 100], [pb["richness"].iloc[0], pb["richness"].iloc[-1]],
                  s=16, color=c, zorder=3)
        b.text(1, pb["richness"].iloc[0] - 7, f"{pb['richness'].iloc[0]:.0f}",
               fontsize=7, color=c)
        b.text(94, pb["richness"].iloc[-1] + 4, f"{pb['richness'].iloc[-1]:.0f}",
               fontsize=7, color=c)
    b.set_xlabel("studies, ranked (%)"); b.set_ylabel("mean taxa per sample")
    b.set_title("Mean richness per study, within one cohort")
    b.legend(loc="upper left")
    tidy(b, ygrid=True)
    save(fig, "batchspread")


# ── 4. cohorts: N and batch count ───────────────────────────────────────────
def fig_cohorts():
    #                cohort                 N       batches   dx   dy   ha      color
    rows = [("combined4",            1343,   4,   0,  -12, "center", C1),
            ("combined10",           4994,  10,   0,  -12, "center", C1),
            ("healthy_nonnewborn",   7620,  36, -10,    0, "right",  C1),
            ("healthy_age12plus",    7209,  33,  10,  -10, "left",   C3),
            ("disease_nonnewborn",  10349,  47,  10,    4, "left",   C1),
            ("hmc_qc",             101736, 213, -10,   -4, "right",  C1),
            ("hmc_denovo",         145773, 390,   0,   12, "center", C1)]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for name, N, nb, dx, dy, ha, color in rows:
        ax.scatter([N], [nb], s=70, color=color, zorder=3)
        ax.annotate(name, (N, nb), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, va="center", fontsize=7.5, color=INK)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("samples $N$"); ax.set_ylabel("batches (studies / projects)")
    ax.set_xlim(500, 1.1e6); ax.set_ylim(2.0, 1100)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("Cohort scale: two orders of magnitude in both directions",
                 fontsize=8.5, loc="left")
    tidy(ax, xgrid=True, ygrid=True)
    save(fig, "cohorts")


# ── 5. main comparison: h^2 by model and cohort ─────────────────────────────
def fig_main():
    coh = ["vatanen", "hmp_ibdmdb", "jiez", "yachida", "combined4",
           "healthy_nonnewborn", "disease_nonnewborn", "hmc_qc"]
    dm  = [.000499, .000716, .000132, .000133, .000410, .017329, .008070, .001572]
    dtm = [.000773, .000576, 0.0,     .000047, .000284, .002596, .005182, .001718]
    cfm = [.000404, .001196, .001777, .001599, .001437, .016722, .017326, np.nan]
    ln  = [.055562, .069398, .185436, .147556, .009614, .248484, .248621, .136860]
    ltn = [.095477, .089858, .167299, .176806, .013915, .248944, .252367, .147075]
    FLOOR = 3e-5

    fig, ax = plt.subplots(figsize=(8.6, 2.6))
    y = np.arange(len(coh))[::-1]

    # the whole logistic-normal family as one range band
    for lo, hi, yi in zip(ln, ltn, y):
        ax.plot([min(lo, hi), max(lo, hi)], [yi, yi], color=MUTE, lw=5,
                solid_capstyle="round", zorder=1)

    for vals, c, lab in [(dm, C1, "DM"), (dtm, C2, "DTM"), (cfm, C3, "CFM")]:
        v = np.array(vals, dtype=float)
        on = v > 0
        ax.scatter(np.clip(v[on], FLOOR, None), y[on], s=36, color=c,
                   zorder=3, label=lab)
        if (~on & ~np.isnan(v)).any():                 # exact zero -> at the floor
            zy = y[(~on) & ~np.isnan(v)]
            ax.scatter([FLOOR] * len(zy), zy, s=36, facecolor="white",
                       edgecolor=c, lw=1.4, zorder=3)
            for yy in zy:
                ax.text(FLOOR * 1.35, yy, "0", fontsize=6.8, color=c, va="center")

    ax.axvline(0.29289, color=MUTE, lw=1.0, ls=(0, (3, 2)), zorder=0)
    ax.text(0.31, y[0] + 0.15, "disjoint\nsupports", fontsize=6.8, color=SUB, va="center")
    ax.text(0.055, y[0] + 0.85, "logistic-normal family (LN\u2013LTN)",
            fontsize=7, color=SUB, ha="center")

    ax.set_xscale("log"); ax.set_xlim(2.2e-5, 1.15)
    ax.set_ylim(-0.7, len(coh) - 0.15)
    ax.set_yticks(y); ax.set_yticklabels(coh, fontsize=7.5)
    ax.set_xlabel("$h^2$ equal-batch, prior generation   (lower is better, log scale)")
    ax.set_title("Conjugate Dirichlet likelihoods win on every cohort",
                 fontsize=8.5, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3,
              handletextpad=0.3, columnspacing=1.8)
    tidy(ax, xgrid=True)
    save(fig, "main")


# ── 6. free_bits: fidelity is not the same as batch removal ────────────────
def fig_freebits():
    coh = ["combined4\n(4)", "healthy\n(42)", "disease\n(64)", "hmc_denovo\n(390)"]
    fb0, fb25 = [1.82, 4.13, 4.75, 19.5], [1.00, 1.08, 1.13, 5.5]
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    x = np.arange(len(coh)); w = 0.36
    ax.bar(x - w/2, fb0,  w, color=C2, label="free_bits = 0")
    ax.bar(x + w/2, fb25, w, color=C1, label="free_bits = 0.25")
    for xi, (a_, b_) in enumerate(zip(fb0, fb25)):
        ax.text(xi - w/2, a_ + 0.5, f"{a_:.1f}×", ha="center", fontsize=7, color=INK)
        ax.text(xi + w/2, b_ + 0.5, f"{b_:.2f}×", ha="center", fontsize=7, color=INK)
    ax.axhline(1.0, color=MUTE, lw=1.0, ls=(0, (3, 2)), zorder=0)
    ax.set_xticks(x); ax.set_xticklabels(coh)
    ax.set_ylabel("batch read from $u$\n(\u00d7 chance;  1 = fully corrected)")
    ax.set_ylim(0, 23)
    ax.set_title("A KL floor is what makes $u$ batch-free")
    ax.legend(loc="upper left")
    tidy(ax, ygrid=True)
    save(fig, "freebits")


# ── 7. protocol: leaky VAMP vs prior generation ─────────────────────────────
def fig_protocol():
    # LN and LTN move together, so they are shown as one grey family line.
    rows = [("DTM",     .000087, .000422, C1),
            ("DM",      .000226, .000322, C1),
            ("MB-GAN",  .001411, .003572, C3),
            ("LN / LTN", (.000515 + .000498) / 2, (.019515 + .022698) / 2, MUTE)]
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    for m, v, pr, c in rows:
        ax.plot([0, 1], [v, pr], color=c, lw=2.2, marker="o", ms=5.5, zorder=3)
        ax.text(-0.06, v, m, ha="right", va="center", fontsize=7.5, color=INK)
    ax.text(1.06, .000422, "4.8\u00d7", ha="left", va="bottom", fontsize=7.5, color=C1)
    ax.text(1.06, .000322, "1.4\u00d7", ha="left", va="top", fontsize=7.5, color=C1)
    ax.text(1.06, .003572, "2.5\u00d7", ha="left", va="center", fontsize=7.5, color=C3)
    ax.text(1.06, .0211,  "38\u201346\u00d7", ha="left", va="center",
            fontsize=7.5, color=SUB, fontweight="bold")
    ax.set_yscale("log"); ax.set_xlim(-0.52, 1.42); ax.set_xticks([0, 1])
    ax.set_xticklabels(["leaky VAMP\n(old protocol)", "prior\n(honest test)"])
    ax.set_ylabel("$h^2$  \u00b7  combined4")
    ax.set_title("The protocol fix inflated the models that needed it most",
                 fontsize=8.5, loc="left")
    tidy(ax, ygrid=True)
    save(fig, "protocol")


# ── 8. architecture schematic (not a data chart) ────────────────────────────
def fig_arch():
    fig, ax = plt.subplots(figsize=(6.0, 2.3))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.0); ax.axis("off")

    def box(x, y, w, h, label, edge=GRID, face="white", fs=7.5, bold=False):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                                   lw=1.3, zorder=2))
        ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=fs,
                color=INK, zorder=3, fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, c=SUB, lw=1.3, style="-|>"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                    arrowprops=dict(arrowstyle=style, color=c, lw=lw,
                                    shrinkA=0, shrinkB=0))

    box(0.0, 2.9, 1.8, 0.95, "counts $x_n$")
    box(2.2, 2.9, 2.4, 0.95, "encoder $q_\\phi$\nFiLM on $s_n$", fs=7)
    box(5.1, 2.9, 1.6, 0.95, "$u_n$", face="#eaf1fb", edge=C1, bold=True)
    box(2.2, 0.9, 2.4, 0.95, "$\\epsilon=f_\\phi(u_n,s_n)$", edge=C2, fs=7)
    box(5.1, 0.9, 1.6, 0.95, "$z_n$", face="#fdeee7", edge=C2, bold=True)
    box(8.0, 1.9, 3.1, 0.95, "decoder $p_\\theta(x\\mid z)$\nnever sees $s_n$", fs=7)

    arrow(1.8, 3.38, 2.2, 3.38)
    arrow(4.6, 3.38, 5.1, 3.38)
    arrow(5.9, 2.9, 5.9, 1.85)                        # u -> z
    arrow(5.1, 3.15, 4.6, 1.75, c=C2)                 # u -> eps
    arrow(4.6, 1.38, 5.1, 1.38, c=C2)                 # eps -> z
    arrow(6.7, 1.38, 8.0, 2.10, c=SUB)                # z -> decoder
    arrow(6.7, 3.38, 8.0, 2.70, c=C1)                 # u -> decoder, batch-free

    ax.text(5.9, 4.10, "batch-free by construction", ha="center",
            fontsize=7, color=C1, fontweight="bold")
    ax.text(5.9, 0.42, "batch-specific", ha="center",
            fontsize=7, color=C2, fontweight="bold")
    ax.text(9.55, 3.30, "set $\\epsilon=0$: decoding $u$ is an\nexact batch-free view",
            ha="center", va="center", fontsize=6.8, color=C1)
    save(fig, "arch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("probe", "sparsity", "batchspread", "cohorts",
                                             "main", "freebits", "protocol", "arch"))
    args = parser.parse_args()
    figures = {"probe": fig_probe, "sparsity": fig_sparsity,
               "batchspread": fig_batchspread, "cohorts": fig_cohorts,
               "main": fig_main, "freebits": fig_freebits,
               "protocol": fig_protocol, "arch": fig_arch}
    if args.only:
        figures[args.only]()
    else:
        for figure in figures.values():
            figure()
        print("all figures written to", OUT)

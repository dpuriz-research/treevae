"""Build a selection deck from the current held-out Chapter 3 results.

Run from the repository root with:
    MPLCONFIGDIR=/private/tmp/mpl-thesis-candidates python3 docs/build_thesis_plot_candidates.py

All output goes to figures/thesis_plot_candidates and docs/thesis_plot_candidates.*.
The source tables are selected by thesis.tex's current \\holdouttrue switch.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "thesis_plot_candidates"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = ["cMD-4", "cMD-10", "Disease", "Healthy", "HMC"]
COHORT_KEYS = ["comb4", "comb10", "dis_nn", "hlth_nn", "hmc_qc"]
MODELS = ["DM", "DTM", "LN", "LTN", "PLN", "PLN--Tree"]
M_LABEL = {"DM": "DM", "DTM": "DTM", "LN": "LN", "LTN": "LTN", "PLN": "PLN", "PLN--Tree": "PLN–Tree"}
COLORS = {
    "DM": "#8092AA", "DTM": "#2364AA", "LN": "#887AB6",
    "LTN": "#13A396", "PLN": "#C36D8A", "PLN--Tree": "#E78343",
}
BG = "#F8FAFD"
INK = "#183247"
MUTED = "#5D7080"
GRID = "#D8E1EA"
BLUE = "#2364AA"
ORANGE = "#E78343"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.edgecolor": "#A9B7C4", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.facecolor": BG, "axes.facecolor": "white",
    "savefig.facecolor": BG,
})


def clean_tex(cell: str) -> str:
    return re.sub(r"\\best\{([^{}]+)\}", r"\1", cell)


def parse_pair(cell: str) -> tuple[float, float]:
    cell = clean_tex(cell)
    match = re.search(r"(-?\d+(?:\.\d+)?)\([^)]*\)\s*/\s*(-?\d+(?:\.\d+)?)\(", cell)
    if not match:
        raise ValueError(f"Could not parse held-out pair: {cell}")
    return float(match[1]), float(match[2])


def parse_arrow(cell: str) -> tuple[float, float]:
    cell = clean_tex(cell)
    match = re.search(r"(-?\d+(?:\.\d+)?)\([^)]*\)\$\\to\$(-?\d+(?:\.\d+)?)\(", cell)
    if not match:
        raise ValueError(f"Could not parse calibration arrow: {cell}")
    return float(match[1]), float(match[2])


def likelihood() -> dict:
    path = ROOT / "thesis_assets/holdout/sec331_likelihood.tex"
    metric = None
    data = defaultdict(dict)
    headers = {
        "Bray--Curtis": "bc", "Richness RMSE (taxa)": "richness",
        "Off-diagonal covariance distance $F$": "cov", "Gaussian-kernel MMD$^2$": "mmd",
    }
    for line in path.read_text().splitlines():
        for tex, key in headers.items():
            if f"\\textit{{{tex}}}" in line:
                metric = key
        match = re.match(r"^(DM|DTM|LN|LTN|PLN|PLN--Tree) &", line)
        if match and metric:
            cells = line.split("&")[1:6]
            assert len(cells) == 5, line
            data[metric][match[1]] = {c: parse_pair(v) for c, v in zip(COHORTS, cells)}
    assert all(set(data[k]) == set(MODELS) for k in headers.values())
    return data


def temperature() -> dict:
    path = ROOT / "thesis_assets/holdout/sec331_temperature_grid.tex"
    metric = None
    data = defaultdict(dict)
    for line in path.read_text().splitlines():
        if "\\textit{Prior Bray--Curtis}" in line:
            metric = "bc"
        elif "\\textit{Prior richness RMSE}" in line:
            metric = "richness"
        elif "\\textit{" in line:
            metric = None
        match = re.match(r"^(DM|DTM|LN|LTN|PLN|PLN--Tree) &", line)
        if match and metric:
            cells = line.split("&")
            assert len(cells) >= 7, line
            data[metric][(match[1], cells[1].strip())] = {
                c: parse_arrow(v) for c, v in zip(COHORTS, cells[2:7])
            }
    return data


def batch_accuracy() -> dict:
    path = ROOT / "thesis_assets/holdout/sec331_batch.tex"
    data = {}
    for line in path.read_text().splitlines():
        match = re.match(r"^(DM|DTM|LN|LTN|PLN|PLN--Tree) &", line)
        if match:
            data[match[1]] = {c: parse_pair(v) for c, v in zip(COHORTS, line.split("&")[1:6])}
    assert len(data) == 6
    return data


def per_study(cohort: str, model: str, filename: str, field: str, mode: str) -> dict[int, float]:
    slugs = {"Disease": "disease_nonnewborn", "HMC": "hmc_qc"}
    candidates = {
        "Disease": {
            "DTM": "disease_nonnewborn_dtm_uzmhattn",
            "LTN": "disease_nonnewborn_ltn_glasso1_uzmhattn",
            "PLN--Tree": "disease_nonnewborn_plntree_lowrank_uzmhattn",
        },
        "HMC": {
            "DTM": "hmc_qc_dtm_uzmhattn",
            "LTN": "hmc_qc_ltn_diag_uzmhattn",
            "PLN--Tree": "hmc_qc_plntree_full_uzmhattn",
        },
    }
    values = defaultdict(list)
    for seed in range(5):
        path = (ROOT / "outputs/holdout" / f"s{seed}" / "sec331_100k"
                / slugs[cohort] / candidates[cohort][model] / filename)
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["mode"] == mode:
                    values[int(row["batch"])].append(float(row[field]))
    n_expected = 45 if cohort == "Disease" else 322
    assert len(values) == n_expected
    assert all(len(v) == 5 for v in values.values())
    return {batch: float(np.mean(v)) for batch, v in values.items()}


def page(title: str, subtitle: str, takeaway: str, source: str):
    fig = plt.figure(figsize=(13.333, 7.5), facecolor=BG)
    fig.text(.048, .945, title, color=INK, fontsize=24, fontweight="bold", va="top")
    fig.text(.048, .884, subtitle, color=MUTED, fontsize=11.5, va="top")
    fig.add_artist(Line2D([.048, .952], [.855, .855], transform=fig.transFigure, color=GRID, lw=1.2))
    fig.text(.048, .105, takeaway, color=INK, fontsize=12.1, fontweight="bold", va="top")
    fig.text(.048, .049, source, color=MUTED, fontsize=8.9, va="top")
    return fig


def axes_style(ax, xgrid=True):
    ax.spines[["top", "right"]].set_visible(False)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.set_axisbelow(True)


SLIDES = []


def save(fig, slug: str, title: str, category: str):
    fig.savefig(OUT / f"{slug}.png", dpi=170)
    fig.savefig(OUT / f"{slug}.pdf")
    plt.close(fig)
    SLIDES.append({"slug": slug, "title": title, "category": category})


def overview():
    fig = plt.figure(figsize=(13.333, 7.5), facecolor=BG)
    fig.text(.07, .79, "Candidate plots for the thesis", color=INK, fontsize=31, fontweight="bold")
    fig.text(.07, .72, "Current held-out results  •  choose the slides worth keeping", color=MUTED, fontsize=15)
    fig.add_artist(Line2D([.07, .93], [.67, .67], transform=fig.transFigure, color=GRID, lw=1.5))
    eda = ["01  Cohort landscape", "02  Within vs between study structure"]
    model = ["03  Prior fidelity frontier", "04  Flat → tree effects", "05  Temperature calibration",
             "06  Study-level MMD", "07  Study-level covariance winners",
             "08  Generation vs reconstruction", "09  Study signal in u"]
    fig.text(.07, .60, "DATA EDA", color=BLUE, fontsize=12, fontweight="bold")
    fig.text(.07, .54, "\n".join(eda), color=INK, fontsize=15, linespacing=1.8, va="top")
    fig.text(.50, .60, "MODEL EDA & COMPARISONS", color=ORANGE, fontsize=12, fontweight="bold")
    fig.text(.50, .54, "\n".join(model), color=INK, fontsize=15, linespacing=1.55, va="top")
    fig.text(.07, .08, "All plots are separately exported as PDF and PNG; sources appear on each slide.", color=MUTED, fontsize=10)
    save(fig, "00_overview", "Overview", "index")


def cohort_landscape(coh):
    title = "01  Five cohorts occupy different data regimes"
    fig = page(title, "Current fitted cohorts; cMD is shotgun/species and HMC is 16S/genus.",
               "HMC combines many more studies with lower detected richness and a higher zero fraction.",
               "Source: thesis_assets/table_3_1.json. cMD subsets overlap; points are fitted cohorts, not independent datasets.")
    ax = fig.add_axes([.08, .22, .39, .55])
    ax2 = fig.add_axes([.57, .22, .36, .55])
    offsets1 = {"cMD-4":(12,5), "cMD-10":(10,-17), "Disease":(10,6), "Healthy":(10,-18), "HMC":(-64,-21)}
    offsets2 = {"cMD-4":(7,-16), "cMD-10":(8,-17), "Disease":(9,8), "Healthy":(-45,-16), "HMC":(-46,9)}
    for name, key in zip(COHORTS, COHORT_KEYS):
        row = coh[key]
        color = ORANGE if name == "HMC" else BLUE
        ax.scatter(row["N"], row["studies"], s=225, c=color, edgecolor="white", linewidth=1.6, zorder=4)
        ax.annotate(name, (row["N"], row["studies"]), xytext=offsets1[name], textcoords="offset points", color=INK, fontsize=10.5)
        ax2.scatter(row["zero"], row["richness"], s=225, c=color, edgecolor="white", linewidth=1.6, zorder=4)
        ax2.annotate(name, (row["zero"], row["richness"]), xytext=offsets2[name], textcoords="offset points", color=INK, fontsize=10.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1000, 10000, 100000], ["1k", "10k", "100k"])
    ax.set_yticks([4, 10, 40, 100, 322], ["4", "10", "40", "100", "322"])
    ax.set_xlim(800, 185000); ax.set_ylim(3, 550)
    ax.set_xlabel("Samples"); ax.set_ylabel("Studies")
    ax.set_title("Scale and study count", loc="left", color=INK, fontweight="bold", pad=15)
    ax2.set_xlim(.515, .675); ax2.set_ylim(42, 70)
    ax2.set_xlabel("Fraction of zero entries"); ax2.set_ylabel("Mean detected taxa / sample")
    ax2.set_title("Sparsity and richness", loc="left", color=INK, fontweight="bold", pad=15)
    axes_style(ax); axes_style(ax2)
    save(fig, "01_cohort_landscape", title, "data EDA")


def study_structure(coh):
    title = "02  Study-associated structure differs across cohorts"
    fig = page(title, "Raw-data Bray–Curtis dissimilarity; paired dots show mean within- and between-study values.",
               "The within/between gap is largest in HMC; study also explains a larger share of distance variation there.",
               "Source: thesis_assets/table_3_1.json. Study differences can mix protocols, geography, and population biology.")
    left = fig.add_axes([.09, .23, .49, .53]); right = fig.add_axes([.69, .23, .23, .53])
    ypos = np.arange(5)[::-1]
    for y, name, key in zip(ypos, COHORTS, COHORT_KEYS):
        d=coh[key]; w=d["bc_within"]; b=d["bc_between"]
        left.plot([w,b],[y,y],color="#B4C2CC",lw=5,zorder=2,solid_capstyle="round")
        left.scatter(w,y,s=140,color=BLUE,edgecolor="white",zorder=3)
        left.scatter(b,y,s=140,color=ORANGE,edgecolor="white",zorder=3)
        right.barh(y,d["r2"],height=.52,color=ORANGE if name=="HMC" else BLUE,alpha=.88)
        right.text(d["r2"]+.012,y,f'{d["r2"]:.2f}',va="center",fontsize=10,color=INK)
    left.set_yticks(ypos,COHORTS); left.set_xlim(.55,.85); left.set_ylim(-.6,4.6)
    left.set_xlabel("Mean Bray–Curtis dissimilarity")
    right.set_yticks(ypos,[""]*5); right.set_xlim(0,.57); right.set_ylim(-.6,4.6)
    right.set_xlabel("Study PERMANOVA R²")
    axes_style(left); axes_style(right)
    left.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=BLUE,markersize=10,label="Within study"),
                         Line2D([0],[0],marker="o",color="none",markerfacecolor=ORANGE,markersize=10,label="Between study")],
                loc="upper left",bbox_to_anchor=(0,1.16),ncol=2,frameon=False,fontsize=10)
    save(fig, "02_study_structure", title, "data EDA")


def frontier(like):
    title = "03  Prior fidelity and richness reveal distinct failures"
    fig=page(title,"Held-out prior generation; lower values are better on both axes. Each panel has its own scale.",
             "DTM controls richness and distributional mismatch; PLN–Tree is competitive in cMD but differs in HMC.",
             "Source: thesis_assets/holdout/sec331_likelihood.tex; five-seed means. Covariance arms were selected by prior BC on these tests.")
    positions=[(.07,.24,.27,.49),(.375,.24,.27,.49),(.68,.24,.27,.49)]
    for cohort,pos in zip(["cMD-10","Disease","HMC"],positions):
        ax=fig.add_axes(pos)
        xs=[];ys=[]
        for m in MODELS:
            x=like["bc"][m][cohort][0];y=like["richness"][m][cohort][0]
            xs.append(x);ys.append(y)
            ax.scatter(x,y,s=110,color=COLORS[m],edgecolor="white",linewidth=1.3,zorder=4)
            if m in ("DTM","DM"):
                dx=7;dy=7 if m=="DM" else -14
            else:
                dx=6;dy=5
            ax.annotate(M_LABEL[m],(x,y),xytext=(dx,dy),textcoords="offset points",fontsize=9,color=INK)
        ax.set_xlim(0,max(xs)*1.19);ax.set_ylim(0,max(ys)*1.17)
        ax.set_title(cohort,color=INK,fontweight="bold",pad=12)
        ax.set_xlabel("Prior Bray–Curtis energy")
        if cohort=="cMD-10":ax.set_ylabel("Prior richness RMSE (taxa)")
        axes_style(ax)
    save(fig,"03_prior_frontier",title,"model EDA")


def tree_effect(like):
    title="04  Tree structure lowers prior Bray–Curtis in every matched pair"
    fig=page(title,"Percentage reduction from flat to tree likelihood; the 15 cells compare matched families and cohorts.",
             "All 15 tree variants have lower held-out mean prior Bray–Curtis energy; improvement size varies.",
             "Source: thesis_assets/holdout/sec331_likelihood.tex; arms selected on prior BC, so these differences are descriptive.")
    ax=fig.add_axes([.13,.23,.73,.53])
    pairs=[("DM","DTM"),("LN","LTN"),("PLN","PLN--Tree")]
    values=np.array([[100*(1-like["bc"][b][c][0]/like["bc"][a][c][0]) for c in COHORTS] for a,b in pairs])
    im=ax.imshow(values,cmap="YlGnBu",vmin=0,vmax=90,aspect="auto")
    ax.set_xticks(range(5),COHORTS);ax.set_yticks(range(3),["DM → DTM","LN → LTN","PLN → PLN–Tree"])
    ax.tick_params(length=0)
    for i in range(3):
        for j in range(5):
            ax.text(j,i,f"{values[i,j]:.0f}%",ha="center",va="center",fontsize=17,fontweight="bold",color="white" if values[i,j]>57 else INK)
    for s in ax.spines.values():s.set_visible(False)
    cbar=fig.colorbar(im,ax=ax,fraction=.026,pad=.027)
    cbar.set_label("Reduction in prior Bray–Curtis energy",fontsize=10,color=INK)
    save(fig,"04_tree_effect",title,"model comparison")


def calibration(like,temp):
    title="05  Tail temperature improves richness with little BC movement"
    fig=page(title,"Selected LTN and PLN–Tree covariance cells; hollow = baseline, filled = T=0.3, c=10⁻³.",
             "Calibration cuts prior richness error for both families; DTM still has the lowest richness error.",
             "Source: thesis_assets/holdout/sec331_temperature_grid.tex and sec331_likelihood.tex; held-out five-seed means.")
    selected={
        "cMD-10":{"LTN":"GL $\\lambda=10$","PLN--Tree":"full"},
        "Disease":{"LTN":"GL $\\lambda=1$","PLN--Tree":"low-rank ($r=8$)"},
        "HMC":{"LTN":"diagonal","PLN--Tree":"full"},
    }
    positions=[(.07,.24,.27,.49),(.375,.24,.27,.49),(.68,.24,.27,.49)]
    for cohort,pos in zip(selected,positions):
        ax=fig.add_axes(pos)
        xmax=.105 if cohort=="Disease" else .085 if cohort=="cMD-10" else .235
        ax.set_xlim(0,xmax*1.13);ax.set_ylim(0,50)
        for m in ("LTN","PLN--Tree"):
            cov=selected[cohort][m]
            x0,x1=temp["bc"][(m,cov)][cohort]
            y0,y1=temp["richness"][(m,cov)][cohort]
            assert abs(x0-like["bc"][m][cohort][0])<.00011
            assert abs(y0-like["richness"][m][cohort][0])<.011
            ax.plot([x0,x1],[y0,y1],color=COLORS[m],lw=2.2,zorder=2)
            ax.scatter(x0,y0,s=135,facecolor="white",edgecolor=COLORS[m],linewidth=2,zorder=4)
            ax.scatter(x1,y1,s=135,facecolor=COLORS[m],edgecolor="white",linewidth=1,zorder=5)
            ax.annotate("",(x1,y1+1.0),(x0,y0-1.0),arrowprops=dict(arrowstyle="-|>",color=COLORS[m],lw=1.8))
            ax.annotate(M_LABEL[m],(x0,y0),xytext=(5,7),textcoords="offset points",color=INK,fontsize=9)
        dx=like["bc"]["DTM"][cohort][0];dy=like["richness"]["DTM"][cohort][0]
        ax.scatter(dx,dy,s=145,marker="D",color=COLORS["DTM"],edgecolor="white",zorder=5)
        ax.annotate("DTM",(dx,dy),xytext=(6,6),textcoords="offset points",fontsize=9,color=INK)
        ax.set_title(cohort,color=INK,fontweight="bold",pad=12)
        ax.set_xlabel("Prior Bray–Curtis energy")
        if cohort=="cMD-10":ax.set_ylabel("Prior richness RMSE (taxa)")
        axes_style(ax)
    save(fig,"05_temperature",title,"model EDA")


def mmd_studies():
    title="06  Prior distributional fit varies across studies"
    fig=page(title,"Each dot is one study, averaged over five held-out seeds; bars show 10th–90th percentiles and the median.",
             "On prior CLR MMD², DTM is lowest for most disease studies and all 322 HMC studies in this three-model comparison.",
             "Source: outputs/holdout/s0–s4/sec331_100k/*/metrics_mmd_per_batch_test.csv. Small negative estimates are sampling noise.")
    for cohort,pos in [("Disease",(.08,.23,.39,.53)),("HMC",(.55,.23,.39,.53))]:
        ax=fig.add_axes(pos)
        rng=np.random.default_rng(27)
        for i,m in enumerate(["DTM","LTN","PLN--Tree"]):
            vals=np.array(list(per_study(cohort,m,"metrics_mmd_per_batch_test.csv","mmd2_clr","prior").values()))
            y=2-i
            jitter=rng.normal(0,.075,len(vals))
            ax.scatter(vals,y+jitter,s=22 if cohort=="Disease" else 12,alpha=.32 if cohort=="Disease" else .17,
                       color=COLORS[m],edgecolor="none",zorder=2)
            lo,med,hi=np.quantile(vals,[.1,.5,.9])
            ax.plot([lo,hi],[y,y],color=COLORS[m],lw=6,solid_capstyle="round",zorder=4)
            ax.scatter(med,y,s=65,marker="|",color="white",linewidth=1.5,zorder=5)
            ax.text(.98,y+.17,f"median {med:.3f}",transform=ax.get_yaxis_transform(),ha="right",fontsize=9,color=MUTED)
        ax.axvline(0,color=INK,lw=.8,alpha=.6)
        ax.set_yticks([2,1,0],["DTM","LTN","PLN–Tree"])
        ax.set_ylim(-.5,2.6)
        ax.set_xlim(-.025,.5 if cohort=="Disease" else .58)
        ax.set_xlabel("Prior CLR MMD²")
        ax.set_title(f"{cohort} · {45 if cohort=='Disease' else 322} studies",color=INK,fontweight="bold",pad=13)
        axes_style(ax)
    save(fig,"06_study_mmd",title,"model EDA")


def covariance_winners():
    title="07  Which model matches taxon covariance within each study?"
    fig=page(title,"Share of studies with lowest five-seed mean off-diagonal covariance distance F among DTM, LTN, PLN–Tree.",
             "DTM leads for independent prior draws; PLN–Tree leads for posterior reconstructions in these cohorts.",
             "Source: outputs/holdout/s0–s4/sec331_100k/*/metrics_cov_per_batch_test.csv. Prior and posterior use different estimands.")
    ax=fig.add_axes([.17,.23,.69,.51])
    labels=[];counts=[]
    for cohort in ("Disease","HMC"):
        for mode in ("prior","posterior"):
            d={m:per_study(cohort,m,"metrics_cov_per_batch_test.csv","offdiag",mode) for m in ("DTM","LTN","PLN--Tree")}
            ids=set.intersection(*(set(v) for v in d.values()))
            c={m:0 for m in d}
            for k in ids:c[min(d,key=lambda m:d[m][k])]+=1
            labels.append(f"{cohort} · {mode}")
            counts.append((len(ids),c))
    ypos=np.arange(4)[::-1]
    for y,(n,c) in zip(ypos,counts):
        left=0
        for m in ("DTM","LTN","PLN--Tree"):
            share=c[m]/n
            ax.barh(y,share,left=left,height=.58,color=COLORS[m],edgecolor=BG,linewidth=1)
            if share>.065:ax.text(left+share/2,y,f"{c[m]}/{n}",ha="center",va="center",fontsize=11,color="white",fontweight="bold")
            left+=share
    ax.set_yticks(ypos,labels);ax.set_xlim(0,1);ax.set_ylim(-.5,3.5)
    ax.set_xlabel("Fraction of studies")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes_style(ax)
    ax.legend(handles=[Line2D([0],[0],color=COLORS[m],lw=8,label=M_LABEL[m]) for m in ("DTM","LTN","PLN--Tree")],
              loc="upper center",bbox_to_anchor=(.5,1.18),ncol=3,frameon=False)
    save(fig,"07_covariance_winners",title,"model EDA")


def generation_reconstruction(like):
    title="08  Different models lead for generation and reconstruction"
    fig=page(title,"Held-out Bray–Curtis; prior = distributional energy of independent draws, posterior = paired reconstruction error.",
             "DTM wins prior generation in Disease and HMC; PLN–Tree wins posterior reconstruction in all three cohorts.",
             "Source: thesis_assets/holdout/sec331_likelihood.tex. Compare models within a panel; prior and posterior values are different estimands.")
    cohorts=["cMD-10","Disease","HMC"]
    for mode,pos in [(0,(.08,.24,.39,.49)),(1,(.56,.24,.39,.49))]:
        ax=fig.add_axes(pos)
        xs=np.arange(3);width=.33
        for k,m in enumerate(("DTM","PLN--Tree")):
            vals=[like["bc"][m][c][mode] for c in cohorts]
            bars=ax.bar(xs+(k-.5)*width,vals,width,color=COLORS[m],label=M_LABEL[m],edgecolor="white")
            for bar,val in zip(bars,vals):
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+(.0015 if mode==0 else .012),f"{val:.3f}",ha="center",fontsize=9,color=INK)
        ax.set_xticks(xs,cohorts);ax.set_xlim(-.55,2.55)
        ax.set_ylim(0,.075 if mode==0 else .7)
        ax.set_ylabel("Bray–Curtis energy" if mode==0 else "Paired Bray–Curtis error")
        ax.set_title("Prior generation" if mode==0 else "Posterior reconstruction",color=INK,fontweight="bold",pad=14)
        axes_style(ax,False)
        ax.grid(axis="y",color=GRID,lw=.8);ax.set_axisbelow(True)
        if mode==0:ax.legend(loc="upper left",frameon=False,ncol=2,fontsize=10)
    save(fig,"08_generation_reconstruction",title,"model comparison")


def study_signal(batch):
    title="09  Study predictability in u is a diagnostic, not a target alone"
    fig=page(title,"Cross-validated study-label accuracy from the shared latent u; dashed line is chance accuracy.",
             "Study information remains in every u representation; lower accuracy alone does not establish a better latent space.",
             "Source: thesis_assets/holdout/sec331_batch.tex; five-seed means. Study labels mix technical and population differences.")
    chance={"cMD-4":.25,"cMD-10":.10,"Disease":1/45,"Healthy":1/36,"HMC":1/322}
    positions=[(.06+i*.19,.25,.165,.48) for i in range(5)]
    for cohort,pos in zip(COHORTS,positions):
        ax=fig.add_axes(pos)
        vals=[batch[m][cohort][0] for m in MODELS]
        ax.bar(np.arange(6),vals,color=[COLORS[m] for m in MODELS],width=.72)
        ax.axhline(chance[cohort],color=INK,lw=1.2,ls="--")
        ax.set_ylim(0,.51);ax.set_xlim(-.6,5.6)
        ax.set_xticks(np.arange(6),[M_LABEL[m] for m in MODELS],rotation=56,ha="right",fontsize=8.5)
        ax.set_title(cohort,color=INK,fontweight="bold",pad=12)
        if cohort=="cMD-4":ax.set_ylabel("Study-label accuracy in u")
        else:ax.tick_params(axis="y",labelleft=False)
        axes_style(ax,False)
        ax.grid(axis="y",color=GRID,lw=.7);ax.set_axisbelow(True)
    save(fig,"09_study_signal",title,"model EDA")


def write_deck():
    # Full-slide PDF images preserve both typography and vector chart elements.
    lines=[r"\documentclass[aspectratio=169]{beamer}",r"\usepackage{graphicx}",
           r"\setbeamertemplate{navigation symbols}{}",r"\setbeamertemplate{footline}{}",
           r"\begin{document}"]
    for item in SLIDES:
        path=(OUT/f'{item["slug"]}.pdf').as_posix()
        lines += [r"\begin{frame}[plain]",r"\centering\includegraphics[width=\paperwidth,height=\paperheight]{"+path+r"}",r"\end{frame}"]
    lines.append(r"\end{document}")
    (ROOT/"docs/thesis_plot_candidates.tex").write_text("\n".join(lines)+"\n")
    (ROOT/"docs/thesis_plot_candidates.json").write_text(json.dumps(SLIDES,indent=2)+"\n")


def contact_sheet():
    width,height=720,405
    sheet=Image.new("RGB",(2*width,5*(height+34)),"#e6eaf0")
    draw=ImageDraw.Draw(sheet)
    for i,item in enumerate(SLIDES):
        preview=Image.open(OUT/f'{item["slug"]}.png').convert("RGB")
        preview.thumbnail((width,height))
        x=(i%2)*width;y=(i//2)*(height+34)
        sheet.paste(preview,(x,y))
        draw.text((x+8,y+height+7),item["slug"],fill=INK)
    sheet.save(OUT/"contact_sheet.png")


def export_decks():
    tex=ROOT/"docs/thesis_plot_candidates.tex"
    result=subprocess.run(
        ["pdflatex","-interaction=nonstopmode","-halt-on-error","-output-directory","docs",str(tex)],
        cwd=ROOT,capture_output=True,text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout[-3000:]+result.stderr[-1000:])
    for suffix in ("aux","log","nav","out","snm","toc"):
        (ROOT/f"docs/thesis_plot_candidates.{suffix}").unlink(missing_ok=True)

    markdown="\n\n---\n\n".join(
        f'![](../figures/thesis_plot_candidates/{item["slug"]}.png)' for item in SLIDES
    )+"\n"
    (ROOT/"docs/thesis_plot_candidates.md").write_text(markdown)
    pptx=ROOT/"docs/thesis_plot_candidates.pptx"
    subprocess.run(
        ["pandoc","docs/thesis_plot_candidates.md","-t","pptx","-o",str(pptx),
         "--slide-level=1","--resource-path=docs:."],cwd=ROOT,check=True,
    )
    # Pandoc centers images with wide margins. The image itself is a complete
    # 16:9 slide, so fill the slide canvas exactly in the PowerPoint export.
    with tempfile.NamedTemporaryFile(suffix=".pptx",dir=pptx.parent,delete=False) as tmp:
        patched=Path(tmp.name)
    try:
        with ZipFile(pptx,"r") as source, ZipFile(patched,"w") as target:
            for info in source.infolist():
                data=source.read(info.filename)
                if re.fullmatch(r"ppt/slides/slide\d+\.xml",info.filename):
                    match=re.search(rb"<a:xfrm(?: [^>]*)?>.*?</a:xfrm>",data,re.S)
                    if not match:raise ValueError(f"No image transform in {info.filename}")
                    block=match[0]
                    block=re.sub(rb"<a:off[^>]*/>",b'<a:off x="0" y="0" />',block,count=1)
                    block=re.sub(rb"<a:ext[^>]*/>",b'<a:ext cx="9144000" cy="5143500" />',block,count=1)
                    data=data[:match.start()]+block+data[match.end():]
                target.writestr(info,data)
        patched.chmod(0o644)
        patched.replace(pptx)
    finally:
        patched.unlink(missing_ok=True)


def main():
    coh=json.loads((ROOT/"thesis_assets/table_3_1.json").read_text())
    like=likelihood();temp=temperature();batch=batch_accuracy()
    overview();cohort_landscape(coh);study_structure(coh);frontier(like);tree_effect(like)
    calibration(like,temp);mmd_studies();covariance_winners();generation_reconstruction(like);study_signal(batch)
    write_deck()
    contact_sheet()
    export_decks()
    print(f"Wrote {len(SLIDES)} slides to docs/thesis_plot_candidates.pdf and .pptx")


if __name__=="__main__":
    main()

"""Export current cMD/HMC study-structure figures for the thesis motivation.

The figures use the values already computed in thesis_assets/table_2_1.json
and table_3_1.json. Their source scripts compute Bray--Curtis and PERMANOVA
R² on a seeded 2,000-sample subsample; within/between means weight studies
equally. Raw cMD abundances are not required to reproduce these plots.

Run from the repository root:
    MPLCONFIGDIR=/private/tmp/mpl-pooling python3 experiments/plot_study_pooling_motivation.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "study_pooling_motivation"
OUT.mkdir(parents=True, exist_ok=True)
TABLE2 = json.loads((ROOT / "thesis_assets" / "table_2_1.json").read_text())
TABLE3 = json.loads((ROOT / "thesis_assets" / "table_3_1.json").read_text())

BG = "#F8FAFD"
INK = "#183247"
MUTED = "#587082"
GRID = "#D7E1E9"
BLUE = "#2364AA"
ORANGE = "#E78343"
TEAL = "#149E91"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11.5,
    "figure.facecolor": BG, "axes.facecolor": "white",
    "axes.edgecolor": "#A9BAC7", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "savefig.facecolor": BG,
})


def row(source: str, key: str, label: str) -> dict:
    data = TABLE2[key] if source == "table_2_1" else TABLE3[key]
    w, b = float(data["bc_within"]), float(data["bc_between"])
    assert 0 <= w <= 1 and 0 <= b <= 1 and b >= w
    return {
        "source": source, "key": key, "label": label,
        "samples": int(data["N"]), "studies": int(data["studies"]),
        "within_bc": w, "between_bc": b, "gap_bc": b - w,
        "study_r2": float(data["r2"]),
    }


def save(fig, name: str):
    fig.savefig(OUT / f"{name}.png", dpi=190)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def style(ax, axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def descriptive_comparison(rows: list[dict]):
    fig = plt.figure(figsize=(12.8, 7.2), facecolor=BG)
    fig.text(.055, .94, "Pooling studies exposes substantial compositional structure",
             fontsize=22, fontweight="bold", color=INK, va="top")
    fig.text(.055, .882, "Descriptive post-QC cohorts from the thesis dataset comparison",
             fontsize=11.5, color=MUTED, va="top")
    fig.add_artist(Line2D([.055,.945],[.853,.853],transform=fig.transFigure,color=GRID,lw=1.2))
    left = fig.add_axes([.13, .28, .47, .48])
    right = fig.add_axes([.69, .28, .22, .48])
    y = [1,0]
    for yi,r in zip(y,rows):
        left.plot([r["within_bc"],r["between_bc"]],[yi,yi],color="#B7C5D0",lw=6,
                  solid_capstyle="round",zorder=2)
        left.scatter(r["within_bc"],yi,s=180,color=BLUE,edgecolor="white",linewidth=1.4,zorder=3)
        left.scatter(r["between_bc"],yi,s=180,color=ORANGE,edgecolor="white",linewidth=1.4,zorder=3)
        left.text(r["within_bc"],yi+.13,f'{r["within_bc"]:.3f}',ha="center",color=BLUE,fontsize=11)
        left.text(r["between_bc"],yi+.13,f'{r["between_bc"]:.3f}',ha="center",color=ORANGE,fontsize=11)
        left.text(.845,yi-.15,f'gap {r["gap_bc"]:.3f}',ha="right",color=INK,fontsize=10.4)
        right.barh(yi,r["study_r2"],height=.46,color=TEAL if r["key"]=="cmd" else ORANGE)
        right.text(r["study_r2"]+.015,yi,f'{r["study_r2"]:.3f}',va="center",color=INK,fontsize=11)
    left.set_yticks(y,[f'{r["label"]}\n{r["studies"]} studies' for r in rows])
    left.set_xlim(.54,.86);left.set_ylim(-.55,1.55)
    left.set_xlabel("Mean Bray–Curtis dissimilarity")
    right.set_yticks(y,[""]*2);right.set_xlim(0,.57);right.set_ylim(-.55,1.55)
    right.set_xlabel("Study PERMANOVA R²")
    right.set_title("Study association",loc="left",fontsize=13,fontweight="bold",color=INK,pad=22)
    style(left);style(right)
    fig.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=BLUE,markersize=10,label="Within study"),
                        Line2D([0],[0],marker="o",color="none",markerfacecolor=ORANGE,markersize=10,label="Between study")],
               loc="upper left",bbox_to_anchor=(.13,.81),ncol=2,frameon=False,fontsize=10.3)
    fig.text(.055,.173,
             "Within each cohort, between-study pairs are more dissimilar: Δ 0.107 in cMD and Δ 0.208 in HMC.",
             color=INK,fontsize=12.3,fontweight="bold",va="top")
    fig.text(.055,.108,
             "Source: thesis_assets/table_2_1.json; seeded 2,000-sample subsample, equal-study means. cMD: shotgun species; HMC: 16S genera.",
             color=MUTED,fontsize=9.1,va="top")
    fig.text(.055,.072,
             "Interpret within each cohort: rank and assay differ; study labels mix measurement and population differences.",
             color=MUTED,fontsize=9.1,va="top")
    save(fig,"01_cmd_hmc_descriptive")


def fitted_cohort_context(rows: list[dict]):
    fig = plt.figure(figsize=(12.8, 7.2), facecolor=BG)
    fig.text(.055,.94,"The size of the study contrast depends on the cMD cohort",
             fontsize=22,fontweight="bold",color=INK,va="top")
    fig.text(.055,.882,"Fitted cohort definitions; cMD subsets overlap and are not independent replicates.",
             fontsize=11.5,color=MUTED,va="top")
    fig.add_artist(Line2D([.055,.945],[.853,.853],transform=fig.transFigure,color=GRID,lw=1.2))
    left = fig.add_axes([.19,.23,.42,.53])
    right = fig.add_axes([.72,.23,.19,.53])
    y=np.arange(len(rows))[::-1]
    for yi,r in zip(y,rows):
        is_hmc=r["key"]=="hmc_qc"
        color=ORANGE if is_hmc else TEAL
        left.plot([r["within_bc"],r["between_bc"]],[yi,yi],color="#B9C8D2",lw=4.5,
                  solid_capstyle="round",zorder=2)
        left.scatter(r["within_bc"],yi,s=120,color=BLUE,edgecolor="white",linewidth=1,zorder=3)
        left.scatter(r["between_bc"],yi,s=120,color=color,edgecolor="white",linewidth=1,zorder=3)
        right.barh(yi,r["study_r2"],height=.58,color=color,alpha=.92)
        right.text(r["study_r2"]+.012,yi,f'{r["study_r2"]:.3f}',va="center",fontsize=9.5,color=INK)
        left.text(.86,yi,f'Δ {r["gap_bc"]:.3f}',va="center",ha="left",fontsize=9.7,color=INK)
    labels=[f'{r["label"]}  ·  {r["studies"]} studies' for r in rows]
    left.set_yticks(y,labels);left.set_ylim(-.6,len(rows)-.4);left.set_xlim(.55,.96)
    left.set_xlabel("Mean Bray–Curtis dissimilarity")
    left.set_title("Within  →  between study",loc="left",fontsize=13,fontweight="bold",color=INK,pad=18)
    right.set_yticks(y,[""]*len(rows));right.set_ylim(-.6,len(rows)-.4);right.set_xlim(0,.56)
    right.set_xlabel("Study PERMANOVA R²")
    right.set_title("Study association",loc="left",fontsize=13,fontweight="bold",color=INK,pad=18)
    style(left);style(right)
    fig.text(.055,.155,
             "For cMD-10: 0.709 within vs 0.777 between (Δ 0.068). For cMD all: 0.701 vs 0.802 (Δ 0.101).",
             color=INK,fontsize=11.4,fontweight="bold",va="top")
    fig.text(.055,.091,
             "Source: thesis_assets/table_3_1.json; Bray–Curtis and R² use a seeded 2,000-sample subsample. “cMD all” includes small studies.",
             color=MUTED,fontsize=9.1,va="top")
    fig.text(.055,.058,"HMC uses a different assay and taxonomic rank; compare within/between structure within each cohort.",
             color=MUTED,fontsize=9.1,va="top")
    save(fig,"02_fitted_cohort_context")


def main():
    descriptive=[row("table_2_1","cmd","cMD"),row("table_2_1","hmc","HMC")]
    fitted=[
        row("table_3_1","comb4","cMD-4"),
        row("table_3_1","comb10","cMD-10"),
        row("table_3_1","dis_nn","Disease"),
        row("table_3_1","hlth_nn","Healthy"),
        row("table_3_1","cmd_all","cMD all"),
        row("table_3_1","hmc_qc","HMC QC"),
    ]
    assert descriptive[0]["studies"] == 56 and descriptive[1]["studies"] == 322
    assert fitted[1]["studies"] == 10 and fitted[4]["studies"] == 84
    with (OUT/"study_structure_values.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(descriptive[0]))
        writer.writeheader();writer.writerows(descriptive+fitted)
    descriptive_comparison(descriptive)
    fitted_cohort_context(fitted)
    print(f"Wrote 2 figures and exact values to {OUT}")
    for r in descriptive+[fitted[1],fitted[4]]:
        print(f'{r["label"]}: within={r["within_bc"]:.6f}, between={r["between_bc"]:.6f}, '
              f'gap={r["gap_bc"]:.6f}, R2={r["study_r2"]:.6f} ({r["studies"]} studies)')


if __name__=="__main__":
    main()

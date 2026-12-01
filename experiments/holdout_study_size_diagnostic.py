"""Study-size diagnostics for current held-out prior-generation results.

Reads the five seed-specific, per-study test CSVs for the selected Disease and
HMC DTM, LTN, and PLN-Tree arms. No model is refit and no test samples are
regenerated. Run from anywhere with:

    MPLCONFIGDIR=/private/tmp/mpl-study-size python3 experiments/holdout_study_size_diagnostic.py

Writes CSVs, a standalone figure, and a short interpretation to
docs/holdout_insights/study_size_*.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "holdout_insights"
OUTPUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "Disease": {
        "cohort_dir": "disease_nonnewborn",
        "models": {
            "DTM": "disease_nonnewborn_dtm_uzmhattn",
            "LTN": "disease_nonnewborn_ltn_glasso1_uzmhattn",
            "PLN-Tree": "disease_nonnewborn_plntree_lowrank_uzmhattn",
        },
        "n_studies": 45,
    },
    "HMC": {
        "cohort_dir": "hmc_qc",
        "models": {
            "DTM": "hmc_qc_dtm_uzmhattn",
            "LTN": "hmc_qc_ltn_diag_uzmhattn",
            "PLN-Tree": "hmc_qc_plntree_full_uzmhattn",
        },
        "n_studies": 322,
    },
}
MODELS = ("DTM", "LTN", "PLN-Tree")
METRICS = ("mmd2_clr", "offdiag", "offdiag_minus_ref")
COLORS = {"DTM": "#2266A5", "LTN": "#0E9F91", "PLN-Tree": "#E48043"}
LABELS = {
    "mmd2_clr": "Prior CLR MMD²",
    "offdiag": "Prior off-diagonal F",
    "offdiag_minus_ref": "Prior F − F_ref",
}


def prior_rows(path: Path) -> dict[int, dict[str, str]]:
    with path.open(newline="") as handle:
        rows = {int(row["batch"]): row for row in csv.DictReader(handle) if row["mode"] == "prior"}
    if not rows:
        raise ValueError(f"No prior rows in {path}")
    return rows


def read_seed_records() -> list[dict]:
    output = []
    for cohort, spec in RUNS.items():
        for seed in range(5):
            reference = None
            for model, run in spec["models"].items():
                folder = (ROOT / "outputs" / "holdout" / f"s{seed}" / "sec331_100k"
                          / spec["cohort_dir"] / run)
                mmd = prior_rows(folder / "metrics_mmd_per_batch_test.csv")
                cov = prior_rows(folder / "metrics_cov_per_batch_test.csv")
                if set(mmd) != set(cov) or len(mmd) != spec["n_studies"]:
                    raise ValueError(f"Study mismatch for {cohort}, seed {seed}, {model}")
                current_ref = {}
                for batch in sorted(cov):
                    m, f = mmd[batch], cov[batch]
                    n_mmd, n_test = int(m["n_real"]), int(f["n_real"])
                    if not 2 <= n_mmd <= min(n_test, 500):
                        raise ValueError(f"Invalid MMD sample cap for {cohort}/{model}/s{seed}/b{batch}")
                    f_ref = float(f["offdiag_floor"])
                    current_ref[batch] = (n_test, n_mmd, f_ref)
                    f_value = float(f["offdiag"])
                    output.append({
                        "cohort": cohort, "model": model, "seed": seed, "batch": batch,
                        "n_test": n_test, "n_mmd": n_mmd,
                        "mmd2_clr": float(m["mmd2_clr"]),
                        "offdiag": f_value, "f_ref": f_ref,
                        "offdiag_minus_ref": f_value - f_ref,
                    })
                if reference is None:
                    reference = current_ref
                elif any(
                    current_ref[batch][:2] != reference[batch][:2]
                    or abs(current_ref[batch][2] - reference[batch][2]) > 1e-12
                    for batch in reference
                ):
                    raise ValueError(f"Study sizes or F_ref differ across models in {cohort}, seed {seed}")
    return output


def collapse_studies(seeds: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in seeds:
        grouped[(row["cohort"], row["model"], row["batch"])].append(row)
    studies = []
    cols = ("n_test", "n_mmd", "mmd2_clr", "offdiag", "f_ref", "offdiag_minus_ref")
    for (cohort, model, batch), rows in sorted(grouped.items()):
        if {r["seed"] for r in rows} != set(range(5)):
            raise ValueError(f"Missing seed for {cohort}/{model}/b{batch}")
        item = {"cohort": cohort, "model": model, "batch": batch}
        item.update({col: float(np.mean([r[col] for r in rows])) for col in cols})
        studies.append(item)
    for cohort in RUNS:
        baseline = {r["batch"]: r["n_test"] for r in studies if r["cohort"] == cohort and r["model"] == "DTM"}
        for row in studies:
            if row["cohort"] == cohort and row["n_test"] != baseline[row["batch"]]:
                raise ValueError("Mean test-study size differs across models")
        ordered = sorted(baseline, key=lambda batch: (baseline[batch], batch))
        quartiles = {batch: q for q, ids in enumerate(np.array_split(ordered, 4), start=1) for batch in ids}
        for row in studies:
            if row["cohort"] == cohort:
                row["size_quartile"] = quartiles[row["batch"]]
    return studies


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({col: row.get(col, "") for col in columns} for row in rows)


def correlations(studies: list[dict], seeds: list[dict]) -> list[dict]:
    output = []
    for cohort in RUNS:
        for model in MODELS:
            rows = [r for r in studies if r["cohort"] == cohort and r["model"] == model]
            for metric in METRICS:
                result = spearmanr([r["n_test"] for r in rows], [r[metric] for r in rows])
                seed_rhos = []
                for seed in range(5):
                    srows = [r for r in seeds if r["cohort"] == cohort and r["model"] == model and r["seed"] == seed]
                    seed_rhos.append(float(spearmanr([r["n_test"] for r in srows], [r[metric] for r in srows]).statistic))
                output.append({
                    "cohort": cohort, "model": model, "metric": metric,
                    "n_studies": len(rows), "spearman_rho": float(result.statistic),
                    "p_value_descriptive": float(result.pvalue),
                    "seed_rho_min": min(seed_rhos), "seed_rho_max": max(seed_rhos),
                })
        ref_rows = [r for r in studies if r["cohort"] == cohort and r["model"] == "DTM"]
        result = spearmanr([r["n_test"] for r in ref_rows], [r["f_ref"] for r in ref_rows])
        output.append({
            "cohort": cohort, "model": "Reference", "metric": "f_ref",
            "n_studies": len(ref_rows), "spearman_rho": float(result.statistic),
            "p_value_descriptive": float(result.pvalue),
            "seed_rho_min": "", "seed_rho_max": "",
        })
    return output


def quartile_summaries(studies: list[dict]) -> list[dict]:
    result = []
    for cohort in RUNS:
        for q in range(1, 5):
            for model in MODELS:
                rows = [r for r in studies if r["cohort"] == cohort and r["size_quartile"] == q and r["model"] == model]
                for metric in (*METRICS, "f_ref"):
                    values = np.asarray([r[metric] for r in rows])
                    result.append({
                        "cohort": cohort, "size_quartile": q, "model": model, "metric": metric,
                        "n_studies": len(rows), "median_n_test": float(np.median([r["n_test"] for r in rows])),
                        "median": float(np.median(values)), "p10": float(np.quantile(values, .1)),
                        "p90": float(np.quantile(values, .9)),
                    })
    return result


def pairwise_summaries(studies: list[dict]) -> list[dict]:
    result = []
    index = {(r["cohort"], r["model"], r["batch"]): r for r in studies}
    for cohort in RUNS:
        for q in range(1, 5):
            ids = [r["batch"] for r in studies if r["cohort"] == cohort and r["model"] == "DTM" and r["size_quartile"] == q]
            for model in ("LTN", "PLN-Tree"):
                for metric in ("mmd2_clr", "offdiag"):
                    differences = np.asarray([index[(cohort, model, b)][metric] - index[(cohort, "DTM", b)][metric] for b in ids])
                    result.append({
                        "cohort": cohort, "size_quartile": q, "comparator": model,
                        "metric": metric, "n_studies": len(ids),
                        "median_comparator_minus_dtm": float(np.median(differences)),
                        "comparator_better_count": int(np.sum(differences < 0)),
                    })
    return result


def figure(studies: list[dict], quartiles: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    fig.patch.set_facecolor("#F8FAFD")
    for row_i, cohort in enumerate(RUNS):
        for col_i, metric in enumerate(METRICS):
            ax = axes[row_i, col_i]
            ax.set_facecolor("white")
            ax.grid(color="#DCE4EB", lw=.75)
            ax.set_axisbelow(True)
            for model in MODELS:
                rows = [r for r in studies if r["cohort"] == cohort and r["model"] == model]
                ax.scatter([r["n_test"] for r in rows], [r[metric] for r in rows],
                           s=22 if cohort == "Disease" else 9,
                           alpha=.32 if cohort == "Disease" else .13,
                           color=COLORS[model], edgecolor="none")
                qrows = [r for r in quartiles if r["cohort"] == cohort and r["model"] == model and r["metric"] == metric]
                ax.plot([r["median_n_test"] for r in qrows], [r["median"] for r in qrows],
                        color=COLORS[model], lw=2.4, marker="o", markersize=5.5,
                        label=model if row_i == 0 and col_i == 0 else None)
            if metric == "offdiag":
                ref = [r for r in quartiles if r["cohort"] == cohort and r["model"] == "DTM" and r["metric"] == "f_ref"]
                ax.plot([r["median_n_test"] for r in ref], [r["median"] for r in ref],
                        color="#4F5F6D", lw=2, ls="--", marker="s", markersize=4,
                        label="F_ref" if row_i == 0 else None)
            if metric == "offdiag_minus_ref":
                ax.axhline(0, color="#718393", lw=1, ls="--")
            elif metric == "mmd2_clr":
                ax.axhline(0, color="#718393", lw=.8)
            ax.set_xscale("log")
            ax.set_xlabel("Test samples per study (mean over seeds)")
            ax.set_ylabel(LABELS[metric])
            ax.set_title(f"{cohort} · {LABELS[metric]}", loc="left", fontweight="bold", color="#183247", pad=8)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(axes[0, 1].get_legend_handles_labels()[0][-1])
    labels.append("F_ref")
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, .952))
    fig.suptitle("Study size and prior-generation fit", x=.055, y=.995, ha="left", fontsize=18, fontweight="bold", color="#183247")
    fig.text(.055, .022,
             "Dots: one study averaged over five seeds. Lines: medians of equal-count study-size quartiles. "
             "F_ref is a sampling reference, not a lower bound; MMD uses at most 500 test samples per study.",
             color="#526675", fontsize=9)
    fig.tight_layout(rect=(.03, .06, .99, .92), h_pad=2.1, w_pad=2.0)
    fig.savefig(OUTPUT / "study_size_diagnostic.pdf")
    fig.savefig(OUTPUT / "study_size_diagnostic.png", dpi=170)
    plt.close(fig)


def findings(corr: list[dict], studies: list[dict], pairwise: list[dict]) -> None:
    lookup = {(r["cohort"], r["model"], r["metric"]): r["spearman_rho"] for r in corr}
    lines = [
        "# Study-size diagnostic on held-out prior generation", "",
        "This analysis uses five held-out seeds for the selected DTM, LTN, and PLN-Tree arms "
        "in Disease (45 studies) and HMC (322 studies). Each study contributes one five-seed mean; "
        "study-size quartiles have approximately equal numbers of studies.", "",
        "## Main findings", "",
    ]
    for cohort in RUNS:
        raw = ", ".join(f"{m} {lookup[(cohort,m,'offdiag')]:+.2f}" for m in MODELS)
        excess = ", ".join(f"{m} {lookup[(cohort,m,'offdiag_minus_ref')]:+.2f}" for m in MODELS)
        mmd = ", ".join(f"{m} {lookup[(cohort,m,'mmd2_clr')]:+.2f}" for m in MODELS)
        floor = lookup[(cohort, "Reference", "f_ref")]
        lines += [
            f"- **{cohort}:** Spearman ρ between test-study size and raw prior F: {raw}; "
            f"F_ref {floor:+.2f}. After subtracting F_ref, ρ is {excess}. "
            "This attenuation is consistent with a finite-sample contribution to raw F's size trend.",
            f"- **{cohort} MMD²:** Spearman ρ with full test-study size: {mmd}. "
            "These are descriptive across-study associations; the MMD calculation caps real samples at 500 per study.",
        ]
    for cohort in RUNS:
        rows = [r for r in pairwise if r["cohort"] == cohort and r["metric"] == "mmd2_clr"]
        for model in ("LTN", "PLN-Tree"):
            subset = [r for r in rows if r["comparator"] == model]
            wins = sum(r["comparator_better_count"] for r in subset)
            total = sum(r["n_studies"] for r in subset)
            lines.append(f"- **{cohort} model comparison:** {model} has lower prior MMD² than DTM "
                         f"in {wins}/{total} studies across the four size quartiles.")
    lines += [
        "", "## Interpretation limits", "",
        "- F_ref estimates the covariance distance expected from two finite samples of the same distribution. "
        "It is a reference scale, not a hard lower bound; F−F_ref may be negative.",
        "- Study size is observational and may track protocols or population composition. "
        "The Spearman associations do not identify a causal effect of sample size.",
        "- MMD² is an unbiased estimator and can be slightly negative. Its test side is capped at 500 samples, "
        "while prior F uses the full test study. The plotted x-axis is the full test-study size for both metrics.",
        "- Disease uses shotgun species and HMC uses 16S genera, so compare models within a cohort. "
        "The selected covariance arms were chosen on held-out prior Bray–Curtis and these rankings are exploratory.",
        "", "## Files", "",
        "`study_size_seed.csv` contains seed/study values; `study_size_per_study.csv` contains "
        "five-seed means; `study_size_correlations.csv`, `study_size_quartiles.csv`, and "
        "`study_size_pairwise.csv` contain summaries. The figure is available as PDF and PNG.", "",
    ]
    (OUTPUT / "study_size_findings.md").write_text("\n".join(lines))


def main() -> None:
    seeds = read_seed_records()
    studies = collapse_studies(seeds)
    corr = correlations(studies, seeds)
    quartiles = quartile_summaries(studies)
    pairwise = pairwise_summaries(studies)
    write_csv(OUTPUT / "study_size_seed.csv", seeds,
              ["cohort", "model", "seed", "batch", "n_test", "n_mmd", "mmd2_clr", "offdiag", "f_ref", "offdiag_minus_ref"])
    write_csv(OUTPUT / "study_size_per_study.csv", studies,
              ["cohort", "model", "batch", "size_quartile", "n_test", "n_mmd", "mmd2_clr", "offdiag", "f_ref", "offdiag_minus_ref"])
    write_csv(OUTPUT / "study_size_correlations.csv", corr,
              ["cohort", "model", "metric", "n_studies", "spearman_rho", "p_value_descriptive", "seed_rho_min", "seed_rho_max"])
    write_csv(OUTPUT / "study_size_quartiles.csv", quartiles,
              ["cohort", "size_quartile", "model", "metric", "n_studies", "median_n_test", "median", "p10", "p90"])
    write_csv(OUTPUT / "study_size_pairwise.csv", pairwise,
              ["cohort", "size_quartile", "comparator", "metric", "n_studies", "median_comparator_minus_dtm", "comparator_better_count"])
    figure(studies, quartiles)
    findings(corr, studies, pairwise)
    print(f"Wrote study-size diagnostics for Disease and HMC to {OUTPUT}")


if __name__ == "__main__":
    main()

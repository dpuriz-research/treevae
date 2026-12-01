"""Paired reanalysis of the saved held-out tail-temperature grid.

This uses existing generated scores, with no new training or model draws.
Run from the repository root:

    MPLCONFIGDIR=/private/tmp/mpl-calibration python3 experiments/holdout_calibration_analysis.py

Outputs are written under docs/holdout_insights. A cohort/family's covariance
arm is selected exactly as in the active thesis table: lowest five-seed mean
baseline prior Bray--Curtis among its available covariance arms. Temperature
comparisons pair the same trained arm and hold-out seed.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "holdout_insights"
RESULTS.mkdir(parents=True, exist_ok=True)
HOLDOUT = ROOT / "outputs" / "holdout"
COHORTS = {
    "combined4": "cMD-4",
    "combined10": "cMD-10",
    "disease_nonnewborn": "Disease",
    "healthy_nonnewborn": "Healthy",
    "hmc_qc": "HMC",
}
ARMS = {
    "ltn": ["diag", "lowrank", "full", "glasso1", "glasso10", "glasso100"],
    "plntree": ["diag", "lowrank", "full"],
}
SETTINGS = ["baseline", "T0.3_c0.001", "T0.5_c0.001", "T0.3_c0.01", "T0.5_c0.01"]
N_STUDIES = {"combined4": 4, "combined10": 10, "disease_nonnewborn": 45,
             "healthy_nonnewborn": 36, "hmc_qc": 322}
METRICS = {
    "bc": ("paper", "gen_bray_curtis"),
    "richness": ("paper", "gen_richness_rmse"),
    "mmd": ("mmd", "gen_mmd2_clr"),
    "cov": ("cov", "gen_cov_offdiag"),
}
T_CRIT_4 = 2.7764451051977987


def run_dir(cohort: str, family: str, cov: str, seed: int) -> Path:
    return (HOLDOUT / f"s{seed}" / "sec331_100k" / cohort
            / f"{cohort}_{family}_{cov}_uzmhattn")


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def score(cohort: str, family: str, cov: str, seed: int, setting: str) -> dict:
    base = run_dir(cohort, family, cov, seed)
    suffix = "" if setting == "baseline" else f"_{setting}"
    rows = {kind: read_json(base / f"metrics_{kind}_test{suffix}.json")
            for kind in ("paper", "mmd", "cov")}
    # The comparison is within one fitted arm, test split, and kernel scale.
    for kind, row in rows.items():
        assert row["holdout_seed"] == seed, (base, kind, row.get("holdout_seed"))
        assert row["eval_split"] == "test", (base, kind)
        assert row["n_batches_scored"] == N_STUDIES[cohort], (base, kind)
        expected_t = 1.0 if setting == "baseline" else float(setting.split("_")[0][1:])
        expected_c = 0.001 if setting == "baseline" else float(setting.split("_")[1][1:])
        assert row["tail_temp"] == expected_t and row["tail_cutoff"] == expected_c
    metadata = {key: rows["mmd"].get(key) for key in
                ("holdout_seed", "n_eval_rows", "n_batches_scored", "gamma_clr", "mmd_cap", "clr_eps")}
    values = {name: float(rows[kind][key]) for name, (kind, key) in METRICS.items()}
    values["_metadata"] = metadata
    return values


def chosen_arms() -> dict[tuple[str, str], str]:
    chosen = {}
    for cohort in COHORTS:
        for family, covs in ARMS.items():
            means = {
                cov: np.mean([score(cohort, family, cov, seed, "baseline")["bc"]
                              for seed in range(5)])
                for cov in covs
            }
            chosen[(cohort, family)] = min(covs, key=lambda cov: means[cov])
    return chosen


def paired_halfwidth(deltas: list[float]) -> float:
    assert len(deltas) == 5
    return T_CRIT_4 * float(np.std(deltas, ddof=1)) / math.sqrt(5)


def read_per_study(path: Path, field: str) -> dict[int, tuple[int, float]]:
    data = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["mode"] != "prior":
                continue
            batch = int(row["batch"])
            assert batch not in data
            data[batch] = (int(row["n_real"]), float(row[field]))
    return data


def study_deltas(cohort: str, family: str, cov: str, setting: str) -> list[dict]:
    values = defaultdict(lambda: {"mmd": [], "cov": [], "n_real": []})
    files = {"mmd": ("metrics_mmd_per_batch_test", "mmd2_clr"),
             "cov": ("metrics_cov_per_batch_test", "offdiag")}
    for seed in range(5):
        folder = run_dir(cohort, family, cov, seed)
        for metric, (stem, field) in files.items():
            before = read_per_study(folder / f"{stem}.csv", field)
            after = read_per_study(folder / f"{stem}_{setting}.csv", field)
            assert before.keys() == after.keys(), (cohort, family, setting, seed, metric)
            for batch, (n_real, value) in before.items():
                n_after, transformed = after[batch]
                assert n_real == n_after, (cohort, family, setting, seed, metric, batch)
                values[batch][metric].append(transformed - value)
                if metric == "mmd":
                    values[batch]["n_real"].append(n_real)
    rows = []
    for batch, metrics in sorted(values.items()):
        assert all(len(metrics[k]) == 5 for k in ("mmd", "cov", "n_real"))
        assert len(set(metrics["n_real"])) == 1
        rows.append({
            "cohort": COHORTS[cohort], "cohort_slug": cohort,
            "family": family, "covariance": cov, "setting": setting,
            "batch": batch, "n_real": metrics["n_real"][0],
            "mmd_delta": float(np.mean(metrics["mmd"])),
            "cov_delta": float(np.mean(metrics["cov"])),
        })
    return rows


def write_csv(path: Path, rows: list[dict]):
    assert rows
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_analysis():
    selected = chosen_arms()
    seed_rows, summary_rows, study_rows = [], [], []
    for cohort in COHORTS:
        for family in ARMS:
            cov = selected[(cohort, family)]
            baseline = [score(cohort, family, cov, seed, "baseline") for seed in range(5)]
            for setting in SETTINGS[1:]:
                transformed = [score(cohort, family, cov, seed, setting) for seed in range(5)]
                for seed in range(5):
                    assert baseline[seed]["_metadata"] == transformed[seed]["_metadata"]
                for seed in range(5):
                    row = {"cohort": COHORTS[cohort], "cohort_slug": cohort,
                           "family": family, "covariance": cov, "setting": setting,
                           "seed": seed}
                    for metric in METRICS:
                        row[f"{metric}_baseline"] = baseline[seed][metric]
                        row[f"{metric}_transformed"] = transformed[seed][metric]
                        row[f"{metric}_delta"] = transformed[seed][metric] - baseline[seed][metric]
                    seed_rows.append(row)
                studies = study_deltas(cohort, family, cov, setting)
                study_rows.extend(studies)
                row = {"cohort": COHORTS[cohort], "cohort_slug": cohort,
                       "family": family, "covariance": cov, "setting": setting,
                       "n_studies": len(studies),
                       "mmd_studies_improved": sum(r["mmd_delta"] < 0 for r in studies),
                       "cov_studies_improved": sum(r["cov_delta"] < 0 for r in studies)}
                for metric in METRICS:
                    before = [x[metric] for x in baseline]
                    after = [x[metric] for x in transformed]
                    diffs = [a - b for a, b in zip(after, before)]
                    row[f"{metric}_baseline_mean"] = float(np.mean(before))
                    row[f"{metric}_transformed_mean"] = float(np.mean(after))
                    row[f"{metric}_delta_mean"] = float(np.mean(diffs))
                    row[f"{metric}_delta_halfwidth95"] = paired_halfwidth(diffs)
                # Aggregate MMD and F are equal-study means, so the two
                # independently loaded routes should agree to rounding.
                assert abs(row["mmd_delta_mean"] - np.mean([r["mmd_delta"] for r in studies])) < 1e-8
                assert abs(row["cov_delta_mean"] - np.mean([r["cov_delta"] for r in studies])) < 1e-8
                summary_rows.append(row)
    write_csv(RESULTS / "calibration_seed_deltas.csv", seed_rows)
    write_csv(RESULTS / "calibration_study_deltas.csv", study_rows)
    write_csv(RESULTS / "calibration_summary.csv", summary_rows)
    hmc_quartiles = []
    for family in ARMS:
        matching = sorted(
            (r for r in study_rows if r["cohort"] == "HMC" and r["family"] == family
             and r["setting"] == "T0.3_c0.001"),
            key=lambda r: (r["n_real"], r["batch"]),
        )
        for quartile, group in enumerate(np.array_split(matching, 4), start=1):
            hmc_quartiles.append({
                "family": family, "quartile_by_test_study_n": quartile,
                "n_studies": len(group),
                "min_n_real": min(r["n_real"] for r in group),
                "max_n_real": max(r["n_real"] for r in group),
                "mean_mmd_delta": float(np.mean([r["mmd_delta"] for r in group])),
                "mmd_studies_improved": sum(r["mmd_delta"] < 0 for r in group),
            })
    write_csv(RESULTS / "calibration_hmc_quartiles.csv", hmc_quartiles)
    return selected, summary_rows, study_rows, hmc_quartiles


def make_figure(rows: list[dict]):
    # Show both gentler-cutoff temperatures as paired points for each cohort.
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.4), sharex=True, sharey=True)
    fig.patch.set_facecolor("#F8FAFD")
    palette = {"cMD-4": "#2364AA", "cMD-10": "#3B88C8",
               "Disease": "#6965AA", "Healthy": "#13A396", "HMC": "#E78343"}
    for ax, family in zip(axes, ("ltn", "plntree")):
        for cohort in COHORTS.values():
            cells = {r["setting"]: r for r in rows if r["family"] == family and r["cohort"] == cohort}
            a = cells["T0.3_c0.001"]
            b = cells["T0.5_c0.001"]
            xy = [
                (a["richness_baseline_mean"] - a["richness_transformed_mean"], a["mmd_delta_mean"]),
                (b["richness_baseline_mean"] - b["richness_transformed_mean"], b["mmd_delta_mean"]),
            ]
            ax.plot([v[0] for v in xy], [v[1] for v in xy], color=palette[cohort], alpha=.75, lw=1.5)
            ax.scatter(*xy[0], s=92, color=palette[cohort], edgecolor="white", linewidth=1.1, zorder=3)
            ax.scatter(*xy[1], s=92, facecolor="white", edgecolor=palette[cohort], linewidth=2.0, zorder=4)
        ax.axhline(0, color="#536779", lw=1.2, ls="--")
        ax.axvline(0, color="#536779", lw=1.0, ls="--")
        ax.grid(color="#D8E1EA", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("LTN" if family == "ltn" else "PLN–Tree", fontsize=15, fontweight="bold", color="#183247")
        ax.set_xlabel("Decrease in prior richness RMSE (taxa)")
    axes[0].set_ylabel("Change in prior CLR MMD² (negative is better)")
    axes[0].set_xlim(8, 51)
    axes[0].set_ylim(-.012, .004)
    fig.suptitle("Tail calibration has cohort-specific effects on distributional fit",
                 fontsize=17, fontweight="bold", color="#183247", y=.98)
    cohort_handles = [Line2D([0],[0],marker="o",color="none",markerfacecolor=palette[c],
                             markeredgecolor="white",markersize=9,label=c) for c in COHORTS.values()]
    setting_handles = [Line2D([0],[0],marker="o",color="none",markerfacecolor="#536779",
                              markersize=9,label="T=0.3, c=0.001"),
                       Line2D([0],[0],marker="o",color="none",markerfacecolor="white",
                              markeredgecolor="#536779",markersize=9,label="T=0.5, c=0.001")]
    fig.legend(handles=cohort_handles + setting_handles, loc="lower center",ncol=7,
               bbox_to_anchor=(.5,-.01),frameon=False,fontsize=9)
    fig.text(.5,.045,"Each point is a five-seed mean for the thesis-selected covariance arm; lines join settings for one cohort.",
             ha="center",fontsize=8.6,color="#5D7080")
    fig.subplots_adjust(left=.09,right=.98,top=.87,bottom=.19,wspace=.16)
    fig.savefig(RESULTS / "calibration_effects.pdf")
    fig.savefig(RESULTS / "calibration_effects.png", dpi=180)
    plt.close(fig)


def fmt(x: float, decimals=4) -> str:
    return f"{x:+.{decimals}f}"


def write_findings(selected: dict, rows: list[dict], studies: list[dict], quartiles: list[dict]):
    by_key = {(r["cohort"], r["family"], r["setting"]): r for r in rows}
    h_ltn = by_key[("HMC", "ltn", "T0.3_c0.001")]
    h_tree = by_key[("HMC", "plntree", "T0.3_c0.001")]
    h_ltn_05 = by_key[("HMC", "ltn", "T0.5_c0.001")]
    h_tree_05 = by_key[("HMC", "plntree", "T0.5_c0.001")]
    cutoff_counts = {}
    for setting in SETTINGS[1:]:
        cutoff_counts[setting] = sum(r["mmd_delta_mean"] > 0 for r in rows if r["setting"] == setting)
    lines = [
        "# Held-out tail calibration: new paired analysis",
        "",
        "This reanalysis uses the five saved test splits and the thesis-selected covariance arm for each LTN and PLN–Tree cohort. Every delta is transformed minus baseline for the same trained arm and seed. Negative MMD/BC/F deltas mean closer fit; negative richness deltas mean lower error. These are post-hoc comparisons on the same held-out tests, so setting rankings are exploratory.",
        "",
        "## Key result: HMC separates LTN from PLN–Tree",
        "",
        f"- At T=0.3, c=0.001, HMC LTN richness RMSE falls by {-h_ltn['richness_delta_mean']:.2f} taxa, but prior CLR MMD² changes by {fmt(h_ltn['mmd_delta_mean'],5)} ± {h_ltn['mmd_delta_halfwidth95']:.5f} (paired 95% t half-width across five seeds). Only {h_ltn['mmd_studies_improved']}/{h_ltn['n_studies']} studies improve their five-seed mean MMD².",
        f"- The same calibration of HMC PLN–Tree reduces richness RMSE by {-h_tree['richness_delta_mean']:.2f} taxa and changes prior MMD² by {fmt(h_tree['mmd_delta_mean'],5)} ± {h_tree['mmd_delta_halfwidth95']:.5f}; {h_tree['mmd_studies_improved']}/{h_tree['n_studies']} studies improve.",
        f"- At T=0.5, c=0.001, HMC LTN still has MMD² delta {fmt(h_ltn_05['mmd_delta_mean'],5)}, whereas PLN–Tree has {fmt(h_tree_05['mmd_delta_mean'],5)} and richness RMSE {h_tree_05['richness_transformed_mean']:.2f}.",
        "",
        "The HMC MMD direction persists across study-size quartiles:",
        "",
        "| Held-out study-size quartile | LTN mean ΔMMD² | PLN–Tree mean ΔMMD² |",
        "|---|---:|---:|",
    ]
    for quartile in range(1, 5):
        a = next(r for r in quartiles if r["family"] == "ltn" and r["quartile_by_test_study_n"] == quartile)
        b = next(r for r in quartiles if r["family"] == "plntree" and r["quartile_by_test_study_n"] == quartile)
        lines.append(f"| {quartile} (n={a['min_n_real']}–{a['max_n_real']}) | {fmt(a['mean_mmd_delta'],5)} | {fmt(b['mean_mmd_delta'],5)} |")
    lines += [
        "",
        "## Cutoff sensitivity",
        "",
        f"Among the 10 selected cohort/model cells, c=0.001 worsens mean prior CLR MMD² in {cutoff_counts['T0.3_c0.001']}/10 at T=0.3 and {cutoff_counts['T0.5_c0.001']}/10 at T=0.5. The larger cutoff c=0.01 worsens it in {cutoff_counts['T0.3_c0.01']}/10 and {cutoff_counts['T0.5_c0.01']}/10, respectively. The larger cutoff is a poor default in this saved grid.",
        "",
        "## T=0.3, c=0.001: all selected cells",
        "",
        "| Cohort | Family | Covariance | Δ richness RMSE | Δ prior BC | Δ CLR MMD² | MMD-improved studies |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for cohort in COHORTS.values():
        for family in ("ltn", "plntree"):
            r = by_key[(cohort, family, "T0.3_c0.001")]
            lines.append(f"| {cohort} | {'LTN' if family=='ltn' else 'PLN–Tree'} | {r['covariance']} | {fmt(r['richness_delta_mean'],2)} | {fmt(r['bc_delta_mean'],5)} | {fmt(r['mmd_delta_mean'],5)} | {r['mmd_studies_improved']}/{r['n_studies']} |")
    lines += [
        "",
        "## Reproducibility and interpretation",
        "",
        "- Source: `outputs/holdout/s{0..4}/sec331_100k/<cohort>/<run>/metrics_{paper,mmd,cov}_test*.json` and paired `metrics_{mmd,cov}_per_batch_test*.csv`.",
        "- `calibration_summary.csv` contains all 40 selected cell × setting comparisons, baseline and transformed means, and paired seed intervals. `calibration_study_deltas.csv` contains per-study five-seed mean MMD and F changes. `calibration_seed_deltas.csv` retains the five paired seed differences. `calibration_hmc_quartiles.csv` gives the study-size breakdown above.",
        "- The current thesis selects covariance arms using five-seed prior BC on the same test splits. The temperature settings were scored on those splits as well. These results characterize saved experiments; they do not provide an untouched final test set for choosing a setting.",
        "- MMD² is an unbiased estimator and can be slightly negative for finite samples. The comparison uses the same cohort kernel bandwidth and test split within each paired seed.",
        "- No biological phenotype validation is used here.",
        "",
    ]
    (RESULTS / "calibration_findings.md").write_text("\n".join(lines))


def main():
    selected, rows, studies, quartiles = run_analysis()
    make_figure(rows)
    write_findings(selected, rows, studies, quartiles)
    print(f"Analyzed {len(rows)} calibration contrasts and {len(studies)} per-study contrasts; output: {RESULTS}")


if __name__ == "__main__":
    main()

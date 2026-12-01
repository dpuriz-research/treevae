"""Evaluate how reliably held-out seeds select Chapter 3 model arms.

The thesis tables choose arms using the mean prior-generative Bray--Curtis
score from all five held-out seeds. Here each seed is left out in turn: an
arm is selected on the other four seeds, then scored on the omitted seed.

Run from any directory with:
    python3 experiments/holdout_selection_robustness.py

Inputs are the five `metrics_paper_test.json` files for each of 23 main-matrix
arms and five cohorts. This script does not train models or modify thesis.tex.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "holdout_insights"
METRIC = "gen_bray_curtis"
SEEDS = tuple(range(5))
T_95_DF4 = 2.7764451051977987

COHORTS = (
    ("combined4", "cMD-4"),
    ("combined10", "cMD-10"),
    ("disease_nonnewborn", "Disease"),
    ("healthy_nonnewborn", "Healthy"),
    ("hmc_qc", "HMC"),
)

# Mirrors the current sec331_100k main matrix in render_current_ch3_tables.py.
COVARIANCE_ARMS = {
    "dm": (None,),
    "dtm": (None,),
    "ln": ("diag", "lowrank", "full", "glasso1", "glasso10", "glasso100"),
    "ltn": ("diag", "lowrank", "full", "glasso1", "glasso10", "glasso100"),
    "pln": ("diag", "lowrank", "full", "glasso1", "glasso10", "glasso100"),
    "plntree": ("diag", "lowrank", "full"),
}
GAUSSIAN_FAMILIES = ("ln", "ltn", "pln", "plntree")


def run_name(cohort: str, family: str, covariance: str | None) -> str:
    middle = family if covariance is None else f"{family}_{covariance}"
    return f"{cohort}_{middle}_uzmhattn"


def read_scores(cohort: str) -> dict[tuple[str, str | None], tuple[float, ...]]:
    values = {}
    for family, covariances in COVARIANCE_ARMS.items():
        for covariance in covariances:
            name = run_name(cohort, family, covariance)
            scores = []
            for seed in SEEDS:
                path = (ROOT / "outputs" / "holdout" / f"s{seed}" / "sec331_100k"
                        / cohort / name / "metrics_paper_test.json")
                with path.open() as handle:
                    row = json.load(handle)
                if row.get("eval_split") != "test" or row.get("holdout_seed") != seed:
                    raise ValueError(f"Unexpected split/seed metadata in {path}")
                score = float(row[METRIC])
                if not math.isfinite(score):
                    raise ValueError(f"Non-finite {METRIC} in {path}")
                scores.append(score)
            values[(family, covariance)] = tuple(scores)
    if len(values) != 23:
        raise ValueError(f"Expected 23 main-matrix arms, found {len(values)}")
    return values


def arm_label(arm: tuple[str, str | None]) -> str:
    family, covariance = arm
    return family.upper() if covariance is None else f"{family.upper()}:{covariance}"


def mean_score(values: dict, arm: tuple, seeds=SEEDS) -> float:
    return statistics.mean(values[arm][seed] for seed in seeds)


def paired_summary(deltas: list[float]) -> tuple[float, float, float, float]:
    if len(deltas) != 5:
        raise ValueError("Five paired seed differences are required")
    center = statistics.mean(deltas)
    halfwidth = T_95_DF4 * statistics.stdev(deltas) / math.sqrt(len(deltas))
    return center, halfwidth, center - halfwidth, center + halfwidth


def select_leave_one_out(values: dict, arms: list[tuple], seed: int) -> tuple:
    training_seeds = tuple(other for other in SEEDS if other != seed)
    return min(arms, key=lambda arm: mean_score(values, arm, training_seeds))


def selection_row(
    cohort: str, label: str, values: dict, arms: list[tuple], baseline: tuple,
    scope: str,
) -> tuple[dict, list[dict]]:
    full_choice = min(arms, key=lambda arm: mean_score(values, arm))
    choices = [select_leave_one_out(values, arms, seed) for seed in SEEDS]
    choice_counts = Counter(arm_label(arm) for arm in choices)
    test_scores = [values[arm][seed] for seed, arm in zip(SEEDS, choices)]
    baseline_scores = list(values[baseline])
    deltas = [selected - fixed for selected, fixed in zip(test_scores, baseline_scores)]
    center, halfwidth, low, high = paired_summary(deltas)
    row = {
        "cohort": label,
        "cohort_slug": cohort,
        "scope": scope,
        "n_candidate_arms": len(arms),
        "full_five_seed_choice": arm_label(full_choice),
        "full_choice_mean_bc": mean_score(values, full_choice),
        "loo_choices_s0_to_s4": ";".join(arm_label(arm) for arm in choices),
        "loo_choice_counts": ";".join(f"{name}:{count}" for name, count in sorted(choice_counts.items())),
        "loo_agree_with_full_count": sum(arm == full_choice for arm in choices),
        "loo_test_mean_bc": statistics.mean(test_scores),
        "fixed_baseline": arm_label(baseline),
        "fixed_baseline_mean_bc": statistics.mean(baseline_scores),
        "paired_delta_loo_minus_baseline_bc": center,
        "paired_delta_95_t_halfwidth": halfwidth,
        "paired_delta_95_t_low": low,
        "paired_delta_95_t_high": high,
    }
    folds = [
        {
            "cohort": label,
            "cohort_slug": cohort,
            "scope": scope,
            "left_out_seed": seed,
            "selected_arm": arm_label(arm),
            "selected_test_bc": test_scores[seed],
            "fixed_baseline": arm_label(baseline),
            "fixed_baseline_test_bc": baseline_scores[seed],
            "paired_delta_bc": deltas[seed],
        }
        for seed, arm in zip(SEEDS, choices)
    ]
    return row, folds


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: float) -> str:
    return f"{value:+.5f}"


def write_findings(covariance: list[dict], all_arms: list[dict]) -> None:
    stable = sum(row["loo_agree_with_full_count"] == 5 for row in covariance)
    lines = [
        "# Leave-one-seed-out selection robustness",
        "",
        "Each of five held-out seeds is omitted in turn. The arm with the lowest mean "
        "prior-generative Bray–Curtis energy on the other four seeds is selected, then "
        "evaluated on the omitted seed. The full-data choice uses all five seeds and "
        "is shown only as a reference. Lower Bray–Curtis energy is better.",
        "",
        f"Of 20 cohort × Gaussian-family covariance selections, {stable} have the same "
        "choice in all five leave-one-seed-out folds as in the full-data table.",
        "",
        "## Selection across all 23 main arms",
        "",
        "| Cohort | Full-data choice | LOO choices (s0–s4) | LOO BC | Fixed DTM BC | Paired Δ ± 95% t half-width |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in all_arms:
        choices = ", ".join(row["loo_choices_s0_to_s4"].split(";"))
        lines.append(
            f"| {row['cohort']} | {row['full_five_seed_choice']} | {choices} | "
            f"{row['loo_test_mean_bc']:.5f} | {row['fixed_baseline_mean_bc']:.5f} | "
            f"{fmt(row['paired_delta_loo_minus_baseline_bc'])} ± {row['paired_delta_95_t_halfwidth']:.5f} |"
        )
    lines += [
        "",
        "The family choice is stable for cMD-4 (PLN–Tree), Healthy (PLN–Tree), "
        "and HMC (DTM). cMD-10 always selects PLN–Tree but changes its covariance "
        "arm across folds. Disease selects DTM in four folds and PLN–Tree in one.",
        "",
        "## Covariance selection examples",
        "",
    ]
    for cohort, family in (("cMD-10", "plntree"), ("Disease", "plntree"),
                           ("cMD-10", "ltn"), ("Disease", "ltn"), ("Healthy", "ltn")):
        row = next(row for row in covariance if row["cohort"] == cohort and row["scope"] == family)
        lines.append(
            f"- {cohort} {family.upper()}: full-data {row['full_five_seed_choice']}; "
            f"LOO choices {row['loo_choices_s0_to_s4'].replace(';', ', ')}; "
            f"LOO BC {row['loo_test_mean_bc']:.5f} versus fixed diagonal "
            f"{row['fixed_baseline_mean_bc']:.5f}; paired Δ "
            f"{fmt(row['paired_delta_loo_minus_baseline_bc'])} ± "
            f"{row['paired_delta_95_t_halfwidth']:.5f}."
        )
    lines += [
        "",
        "The cMD-10 PLN–Tree full-covariance minimum in the thesis table is "
        "sensitive to which seeds select the arm. Its LOO result does not establish "
        "that diagonal covariance is better: the paired interval crosses zero. "
        "LTN's selected covariance yields lower LOO Bray–Curtis energy than "
        "diagonal covariance for cMD-10, Disease, and Healthy.",
        "",
        "## Interpretation limits",
        "",
        "- The five omitted-seed evaluations share overlapping training samples "
        "and a fixed feature space. The paired t half-widths describe seed variation; "
        "they are not a fully nested validation interval.",
        "- Arms were fit to the same cohort and scored on matched splits within "
        "each seed. This analysis tests selection stability across seeds. It does "
        "not estimate performance on unseen studies.",
        "- The LOO selections use prior Bray–Curtis only. They do not select for "
        "richness, MMD, covariance fidelity, or latent quality.",
        "",
        "## Reproduce",
        "",
        "`python3 experiments/holdout_selection_robustness.py`",
        "",
        "Inputs: `outputs/holdout/s0` through `s4`, `sec331_100k`, "
        "`metrics_paper_test.json`. Outputs: `selection_covariance.csv`, "
        "`selection_all_arms.csv`, and `selection_folds.csv` in this directory.",
        "",
    ]
    (OUT / "selection_findings.md").write_text("\n".join(lines))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    covariance_rows = []
    all_arm_rows = []
    fold_rows = []
    for cohort, label in COHORTS:
        values = read_scores(cohort)
        for family in GAUSSIAN_FAMILIES:
            arms = [(family, covariance) for covariance in COVARIANCE_ARMS[family]]
            row, folds = selection_row(cohort, label, values, arms, (family, "diag"), family)
            covariance_rows.append(row)
            fold_rows.extend(folds)
        all_arms = list(values)
        row, folds = selection_row(cohort, label, values, all_arms, ("dtm", None), "all_23")
        all_arm_rows.append(row)
        fold_rows.extend(folds)
    write_csv(OUT / "selection_covariance.csv", covariance_rows)
    write_csv(OUT / "selection_all_arms.csv", all_arm_rows)
    write_csv(OUT / "selection_folds.csv", fold_rows)
    write_findings(covariance_rows, all_arm_rows)
    print(f"Wrote {len(covariance_rows)} covariance cells, {len(all_arm_rows)} all-arm cells, "
          f"and {len(fold_rows)} omitted-seed folds to {OUT}")


if __name__ == "__main__":
    main()

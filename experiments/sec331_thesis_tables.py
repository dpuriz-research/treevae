#!/usr/bin/env python
"""Render the section-3.3.1 scores as paste-ready LaTeX tables.

One checkpoint is selected per (cohort, likelihood family) using the exact
promotion rule in :mod:`sec331_scoreboard`: among cells within 10% of the best
prior-generative Bray--Curtis score, report the simplest.  Every metric in all
three tables comes from that same checkpoint, avoiding metric-by-metric model
selection.

An incomplete cohort is rendered entirely as ``---``.  This is intentional:
selecting a winner from a partly scored family matrix would bias the table
toward whichever array tasks happened to finish first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.sec331_scoreboard import load, pick  # noqa: E402

FAMILIES = [
    ("dm", "DM"),
    ("dtm", "DTM"),
    ("ln", "LN"),
    ("ltn", "LTN"),
    ("ln_pois", "LN + Poisson start"),
    ("ltn_pois", "LTN + Poisson start"),
    ("pln", "PLN"),
    ("plntree", "PLN-Tree"),
]
COHORT_ORDER = [
    "combined10",
    "combined4",
    "disease_nonnewborn",
    "healthy_nonnewborn",
    "hmc_qc",
]


def configured_runs(config_root: Path) -> dict[str, set[str]]:
    """Expected run-directory names by cohort, read from the configs."""
    out: dict[str, set[str]] = {}
    for path in sorted(config_root.glob("*/*.json")):
        cfg = json.loads(path.read_text())
        run_dir = Path(cfg["out_dir"])
        out.setdefault(run_dir.parent.name, set()).add(run_dir.name)
    return out


def fmt(value: float, kind: str) -> str:
    if kind == "distance":
        return f"{value:.4f}"
    if kind == "richness":
        text = f"{value:,.1f}" if value >= 1000 else f"{value:.1f}"
        return text.replace(",", "{,}")
    if kind == "accuracy":
        return f"{value:.3f}"
    raise ValueError(kind)


def cohort_label(cohort: str) -> str:
    return "\\code{" + cohort.replace("_", "\\_") + "}"


def metric_table(
    selected: dict[tuple[str, str], pd.Series],
    complete: dict[str, bool],
    cohorts: list[str],
    headers: list[str],
    metrics: list[str],
    kinds: list[str],
    caption: str,
    label: str,
) -> str:
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\renewcommand{\\arraystretch}{0.92}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{@{}ll" + "r" * len(metrics) + "@{}}",
        "\\toprule",
        "Cohort & Model & " + " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for cohort_pos, cohort in enumerate(cohorts):
        if complete.get(cohort, False):
            values = np.array(
                [[float(selected[(cohort, family)][metric]) for metric in metrics]
                 for family, _ in FAMILIES]
            )
            minima = values.argmin(axis=0)
        else:
            values = None
            minima = None

        for family_pos, (family, family_label) in enumerate(FAMILIES):
            prefix = cohort_label(cohort) if family_pos == 0 else ""
            if values is None:
                cells = ["---"] * len(metrics)
            else:
                cells = []
                for metric_pos, kind in enumerate(kinds):
                    cell = fmt(values[family_pos, metric_pos], kind)
                    if family_pos == minima[metric_pos]:
                        cell = "\\best{" + cell + "}"
                    cells.append(cell)
            lines.append(
                f"{prefix} & {family_label} & " + " & ".join(cells) + " \\\\"
            )
        if cohort_pos < len(cohorts) - 1:
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def batch_table(
    selected: dict[tuple[str, str], pd.Series],
    complete: dict[str, bool],
    cohorts: list[str],
    caption: str,
) -> str:
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        "\\label{tab:sec331-batch}",
        "\\begin{tabular}{@{}llrrr@{}}",
        "\\toprule",
        "Cohort & Model & $\\mathrm{Acc}_u$ & $\\mathrm{Acc}_z$ & Chance \\\\",
        "\\midrule",
    ]
    for cohort_pos, cohort in enumerate(cohorts):
        for family_pos, (family, family_label) in enumerate(FAMILIES):
            prefix = cohort_label(cohort) if family_pos == 0 else ""
            if not complete.get(cohort, False):
                cells = ["---", "---", "---"]
            else:
                row = selected[(cohort, family)]
                cells = [fmt(float(row[m]), "accuracy")
                         for m in ("acc_u", "acc_z", "chance")]
            lines.append(
                f"{prefix} & {family_label} & " + " & ".join(cells) + " \\\\"
            )
        if cohort_pos < len(cohorts) - 1:
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root", type=Path, default=ROOT / "outputs" / "sec331"
    )
    parser.add_argument(
        "--config-root", type=Path, default=ROOT / "configs" / "treevae" / "sec331"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "thesis_assets" / "sec331_likelihood_tables_partial.tex",
    )
    parser.add_argument("--tolerance", type=float, default=0.10)
    args = parser.parse_args()

    scores = load(args.runs_root)
    required = {
        "gt_bray_curtis", "gt_richness_rmse",
        "gen_bray_curtis", "gen_richness_rmse", "acc_u", "acc_z", "chance",
    }
    missing_columns = required.difference(scores.columns)
    if missing_columns:
        raise SystemExit(f"score files are missing columns: {sorted(missing_columns)}")

    expected = configured_runs(args.config_root)
    observed = {
        cohort: set(group["run_name"])
        for cohort, group in scores.groupby("cohort")
    }
    complete = {
        cohort: bool(names) and names.issubset(observed.get(cohort, set()))
        for cohort, names in expected.items()
    }
    cohorts = [c for c in COHORT_ORDER if c in expected]
    cohorts.extend(sorted(set(expected).difference(cohorts)))

    selected: dict[tuple[str, str], pd.Series] = {}
    for cohort in cohorts:
        if not complete.get(cohort, False):
            continue
        for family, _ in FAMILIES:
            group = scores[(scores["cohort"] == cohort)
                           & (scores["family"] == family)]
            if group.empty:
                raise SystemExit(f"complete cohort {cohort} has no {family} score")
            selected[(cohort, family)], _ = pick(group, args.tolerance)

    score_counts = {
        cohort: len(observed.get(cohort, set())) for cohort in cohorts
    }
    expected_counts = {cohort: len(expected[cohort]) for cohort in cohorts}
    incomplete_note = "; ".join(
        f"{cohort} {score_counts[cohort]}/{expected_counts[cohort]}"
        for cohort in cohorts if not complete.get(cohort, False)
    ) or "none"

    shared = (
        "Each complete-cohort row uses the same promoted checkpoint across all "
        "tables: the simplest configuration within "
        f"{100 * args.tolerance:.0f}\\% of that family's best prior-generative "
        "Bray--Curtis score. Lower is better; within-cohort column minima are "
        "bold. An incomplete cohort is shown entirely as \\code{---}."
    )
    ground_truth = metric_table(
        selected, complete, cohorts,
        ["Bray--Curtis", "Richness RMSE (taxa)"],
        ["gt_bray_curtis", "gt_richness_rmse"],
        ["distance", "richness"],
        "Ground-truth evaluation from posterior-predictive reconstructions. " + shared,
        "tab:sec331-gt",
    )
    generative = metric_table(
        selected, complete, cohorts,
        ["Bray--Curtis", "Richness RMSE (taxa)"],
        ["gen_bray_curtis", "gen_richness_rmse"],
        ["distance", "richness"],
        "Prior-generative fidelity, averaged with equal batch weights. " + shared,
        "tab:sec331-gen",
    )
    batch = batch_table(
        selected, complete, cohorts,
        "Held-out balanced batch-prediction accuracy. Successful correction has "
        "$\\mathrm{Acc}_u<\\mathrm{Acc}_z$, with $\\mathrm{Acc}_u$ ideally near "
        "chance. The same promoted checkpoint is used as in "
        "Tables~\\ref{tab:sec331-gt} and~\\ref{tab:sec331-gen}. An incomplete "
        "cohort is dashed.",
    )
    details = (
        "\\noindent\\footnotesize\\emph{Evaluation details.} "
        "Posterior and prior evaluation use $M=30$ draws. Distance calculations "
        "use at most 200 observed samples per batch and exclude batches with "
        "fewer than 20 observations. Bray--Curtis is reported as the "
        "bias-corrected two-sample energy statistic, so an unbiased estimate may "
        "be negative. Richness RMSE is the root of the squared richness error; "
        "the ground-truth version squares a per-sample error and the generative "
        "version squares a difference of batch means, so the two share units but "
        "not meaning. Zeros are imputed at $10^{-6}$ wherever a logarithm is "
        "taken. Batch prediction uses cross-validated "
        "logistic regression and balanced accuracy; HMC is stratified to at most "
        "20{,}000 observations.\\normalsize"
    )
    provenance = (
        "% Generated by experiments/sec331_thesis_tables.py.\n"
        f"% Scores present: {len(scores)}/{sum(expected_counts.values())}; "
        f"incomplete: {incomplete_note}.\n"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        provenance + ground_truth + "\n\n" + generative + "\n\n"
        + batch + "\n\n" + details + "\n"
    )
    print(f"wrote {args.output}")
    for cohort in cohorts:
        status = "complete" if complete.get(cohort, False) else "DASHED"
        print(
            f"  {cohort:20s} {score_counts[cohort]:3d}/"
            f"{expected_counts[cohort]:3d}  {status}"
        )


if __name__ == "__main__":
    main()

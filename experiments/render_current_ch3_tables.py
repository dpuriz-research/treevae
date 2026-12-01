#!/usr/bin/env python3
"""Render current Chapter 3 tables and explicit pending/untrained status cells.

    $PY experiments/render_current_ch3_tables.py            # in-sample, thesis_assets/
    $PY experiments/render_current_ch3_tables.py --holdout  # test-set means, thesis_assets/holdout/

--holdout reads the five-seed TEST-set means experiments/holdout_aggregate.py
writes under outputs/holdout/_mean (a mirror of outputs/, so every loader below
is unchanged) and writes the same tables, same labels, to thesis_assets/holdout/
plus sec331_holdout_seeds.tex, the seed spread of the main-matrix cells.
thesis.tex's \ifholdout switch selects which directory it inputs.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import table_metrics as tm
from table_metrics import BC, fit_floor_rows, floor_row, num, with_cov
from table_style import style_rows
from table_unstack import unstack  # cohort blocks, one column per metric (no stacked cells)
from table_captions import apply as apply_captions  # author-approved captions by label
from render_extended_results import load_temperature, table_temperature_grid, table_temperature_summary


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "thesis_assets"
#: Where every loader reads metrics_paper.json from; --holdout repoints it.
OUTPUTS = ROOT / "outputs"
HOLDOUT_OUTPUTS = ROOT / "outputs" / "holdout" / "_mean"
HOLDOUT_OUT = ROOT / "thesis_assets" / "holdout"

COHORTS = [
    ("combined4", "cMD--4", "cmd"),
    ("combined10", "cMD--10", "cmd"),
    ("disease_nonnewborn", "Disease", "cmd"),
    ("healthy_nonnewborn", "Healthy", "cmd"),
    ("hmc_qc", "HMC", "hmc"),
]
# Loss, Gaussian-prior, amortization, and heteroscedastic follow-ups were
# submitted only for these cohorts.  Do not render never-submitted cohorts as
# columns of dashes.
FOLLOWUP_COHORTS = [COHORTS[0], COHORTS[3], COHORTS[4]]
FAMILIES = [
    ("dm", "DM", None),
    ("dtm", "DTM", None),
    ("ln", "LN", "glasso1"),
    ("ltn", "LTN", "glasso1"),
    ("pln", "PLN", "glasso1"),
    ("plntree", "PLN--Tree", "full"),
]
MAPS = [
    ("linear", "linear"),
    ("film", "FiLM"),
    ("mlp", "MLP"),
    ("xattn1", "single cross-attn."),
    ("attention", "MrVI-style attention"),
    ("mhattn", "multi-head cross-attn."),
]
PRIOR_ARMS = [
    ("sec331_latent", "base", r"standard normal", "Gaussian"),
    ("sec331_latent", "ugauss", r"Gaussian prior", "Gaussian"),
    ("sec331_latent", "umog10", r"mixture ($K=10$)", "Gaussian"),
    ("sec331_latent", "vamp", r"VampPrior ($K=100$)", "Gaussian"),
    ("sec331_100k_dirichlet10", "udir10",
     r"fixed Dirichlet ($L=10$)", "Dirichlet"),
    ("sec331_100k_dirichlet10", "udirlearn10",
     r"Dirichlet prior ($L=10$)", "Dirichlet"),
    ("sec331_100k_dirichlet10", "uvampdir10",
     r"Dirichlet Vamp ($K=100$)", "Dirichlet"),
]
LOSS_ARMS = [
    ("base", "plain ELBO"),
    ("mrvi0p1", r"$\lambda_z=0.1$"),
    ("mrvi1", r"$\lambda_z=1$"),
    ("mrvi10", r"$\lambda_z=10$"),
    ("betaconst", r"$\beta$ constant"),
    ("betasig", r"$\beta$ sigmoid"),
    ("betacyc", r"$\beta$ cyclical"),
]
AMORT_ARMS = [
    ("base", "deterministic control"),
    ("amortmlp", "MLP-direct"),
    ("amortuz", r"$u\!\to\!z$ conditioner"),
]
COV_ARMS = {
    "dm": [(None, "conjugate")],
    "dtm": [(None, "conjugate")],
    "ln": [("diag", "diagonal"), ("lowrank", r"low-rank ($r=8$)"),
           ("full", "full"), ("glasso1", r"GL $\lambda=1$"),
           ("glasso10", r"GL $\lambda=10$"),
           ("glasso100", r"GL $\lambda=100$")],
    "ltn": [("diag", "diagonal"), ("lowrank", r"low-rank ($r=8$)"),
            ("full", "full"), ("glasso1", r"GL $\lambda=1$"),
            ("glasso10", r"GL $\lambda=10$"),
            ("glasso100", r"GL $\lambda=100$")],
    "pln": [("diag", "diagonal"), ("lowrank", r"low-rank ($r=8$)"),
            ("full", "full"), ("glasso1", r"GL $\lambda=1$"),
            ("glasso10", r"GL $\lambda=10$"),
            ("glasso100", r"GL $\lambda=100$")],
    "plntree": [("diag", "diagonal"),
                ("lowrank", r"low-rank ($r=8$)"), ("full", "full")],
}
ROOT_ARMS = [
    ("fixed1k", "fixed 1k"), ("fixed10k", "fixed 10k"),
    ("fixed20k", "fixed 20k"), ("fixed50k", "fixed 50k"),
    ("fixed100k", "fixed 100k"), ("fixed1m", "fixed 1M"),
    ("real", "observed"), ("poisrate", "batch Poisson"),
    ("poisroot", "latent Poisson--LN"),
]
RAREF_ARMS = [
    ("full", r"100\%"), ("10pct", r"10\%"),
    ("1pct", r"1\%"), ("01pct", r"0.1\%"),
]
ROW_END = " " + chr(92) * 2


def read_score(path: Path) -> dict:
    row = json.loads(path.read_text())
    expected = (0, 30, 500, 1.0, 0.001)
    got = tuple(row.get(k) for k in (
        "eval_seed", "m_draws", "cap_per_batch", "tail_temp", "tail_cutoff"
    ))
    if got != expected:
        raise SystemExit(f"{path}: score provenance {got} != {expected}")
    return with_cov(row, path)


def normalized_config(path: Path) -> dict:
    """Configuration identity excluding documentation and destination only."""
    cfg = json.loads(path.read_text())
    cfg.pop("out_dir", None)
    cfg.pop("_comment", None)
    return cfg


def latent_score(cohort: str, name: str) -> dict | None:
    """Load a current latent score, with a strict HMC-only legacy fallback.

    HMC remains at observed depth in both sweeps.  A legacy score is reusable
    only when the complete model/training configuration is identical after
    removing the output path and explanatory comment.  cMD never falls back:
    its current sweep changes the count protocol to 100,000 reads.
    """
    current = (OUTPUTS / "sec331_100k_latent" / cohort / name
               / "metrics_paper.json")
    if current.exists():
        return read_score(current)
    if cohort != "hmc_qc":
        return None

    current_cfg = (ROOT / "configs" / "treevae" / "sec331_100k_latent"
                   / "hmc" / f"{name}.json")
    legacy_cfg = (ROOT / "configs" / "treevae" / "sec331_latent"
                  / "hmc" / f"{name}.json")
    legacy_score = (OUTPUTS / "sec331_latent" / cohort / name
                    / "metrics_paper.json")
    if not (current_cfg.exists() and legacy_cfg.exists() and legacy_score.exists()):
        return None
    if normalized_config(current_cfg) != normalized_config(legacy_cfg):
        return None
    return read_score(legacy_score)


def conditioner_path(cohort: str, family: str, covariance: str | None,
                     batch_map: str) -> Path:
    middle = family if covariance is None else f"{family}_{covariance}"
    name = f"{cohort}_{middle}_uz{batch_map}"
    return OUTPUTS / "sec331_100k" / cohort / name / "metrics_paper.json"


def load_conditioner() -> dict:
    rows = {}
    missing = []
    for cohort, _, _ in COHORTS:
        for family, _, covariance in FAMILIES:
            for batch_map, _ in MAPS:
                path = conditioner_path(cohort, family, covariance, batch_map)
                if not path.exists():
                    missing.append(path)
                else:
                    rows[(cohort, family, batch_map)] = read_score(path)
    if missing:
        raise SystemExit("missing conditioner scores:\n" + "\n".join(map(str, missing)))
    if len(rows) != 180:
        raise SystemExit(f"conditioner: {len(rows)} cells, expected 180")
    return rows


def cell_columns(cohorts=COHORTS) -> str:
    n_cmd = sum(kind == "cmd" for _, _, kind in cohorts)
    n_hmc = sum(kind == "hmc" for _, _, kind in cohorts)
    return (r">{\columncolor{cmdtint}}c " * n_cmd
            + (r"!{\color{gray!45}\vrule} " if n_cmd and n_hmc else "")
            + r">{\columncolor{hmctint}}c " * n_hmc).rstrip()


def header(lead: list[str], cohorts=COHORTS,
           group_size: str = "footnotesize") -> list[str]:
    n_cmd = sum(kind == "cmd" for _, _, kind in cohorts)
    n_hmc = sum(kind == "hmc" for _, _, kind in cohorts)
    groups = " &" * len(lead)
    if n_cmd:
        groups += (
            rf" \multicolumn{{{n_cmd}}}"
            r"{>{\columncolor{cmdtint}}c"
            + (r"!{\color{gray!45}\vrule}" if n_hmc else "")
            + rf"}}{{\{group_size} cMD --- shotgun, species}}"
        )
    if n_hmc:
        groups += (
            rf" & \multicolumn{{{n_hmc}}}"
            r"{>{\columncolor{hmctint}}c}"
            rf"{{\{group_size} HMC --- 16S, genus}}"
        )
    return [
        " & ".join(lead + [label for _, label, _ in cohorts]) + ROW_END,
        groups + ROW_END,
    ]


def bold_pair(cells: list[list[str]], values: list[list[tuple[float, float] | None]]) -> None:
    """Bold each side of a paired metric independently down every cohort.
    A side that is None (a covariance score not yet synced) is skipped."""
    for j in range(len(values[0]) if values else 0):
        for side in (0, 1):
            live = [i for i in range(len(values)) if values[i][j] is not None
                    and values[i][j][side] is not None]
            if not live:
                continue
            best = min(live, key=lambda i: values[i][j][side])
            parts = cells[best][j].split(" / ")
            parts[side] = tm.embolden(parts[side])
            cells[best][j] = " / ".join(parts)


def fmt_pair(row: dict, m) -> str:
    """Prior / posterior of one displayed measure."""
    return f"{tm.value(row, m.gen, m.digits)} / {tm.value(row, m.gt, m.digits)}"


def pair_values(row: dict, m) -> tuple:
    return (row.get(m.gen), row.get(m.gt))


def block_title(m, ncols: int = 5) -> str:
    return (rf"\multicolumn{{1}}{{@{{}}l}}{{\textit{{{m.title}}}}}"
            + " &" * ncols + r" \\[-2pt]")


def fit_values(row: dict, spec=BC) -> tuple:
    return tuple(row.get(key) for key in spec.keys)


def fmt_fit(row: dict | None, bold: tuple[bool, ...] | None = None,
            spec=BC) -> str:
    """Prior/posterior for each displayed measure in one cell."""
    if row is None:
        return "---"
    values = fit_values(row, spec)
    if all(v is None for v in values):
        return "---"
    bold = bold or (False,) * len(spec.keys)
    texts = [tm.value(row, key, d) for key, d in zip(spec.keys, spec.digits)]
    texts = [tm.embolden(text) if flag else text
             for text, flag in zip(texts, bold)]
    lines = [texts[i] + " / " + texts[i + 1] for i in range(0, len(texts), 2)]
    if len(lines) == 1:
        return lines[0]
    return r"\shortstack{" + r"\\".join(lines) + "}"


def fit_masks(rows: list[list[dict | None]], spec=BC) -> list:
    """Bold all four minima independently down every column."""
    masks = [[[False] * len(spec.keys) for _ in row] for row in rows]
    if not rows:
        return masks
    for cohort_index in range(len(rows[0])):
        for metric_index, key in enumerate(spec.keys):
            live = [i for i, row in enumerate(rows)
                    if row[cohort_index] is not None
                    and row[cohort_index].get(key) is not None]
            if not live:
                continue
            best = min(rows[i][cohort_index][key] for i in live)
            for i in live:
                if rows[i][cohort_index][key] == best:
                    masks[i][cohort_index][metric_index] = True
    return masks


def fit_grid(rows: list[list[dict | None]], spec=BC) -> list[list[str]]:
    """Format an arm-by-cohort grid and bold all four minima independently."""
    masks = fit_masks(rows, spec)
    return [
        [fmt_fit(row, tuple(mask), spec) for row, mask in zip(row_data, row_masks)]
        for row_data, row_masks in zip(rows, masks)
    ]


def selected_conditioner_table(data: dict, spec=BC) -> str:
    selected = {}
    for cohort, _, _ in COHORTS:
        for family, _, _ in FAMILIES:
            selected[(cohort, family)] = min(
                MAPS, key=lambda arm: data[(cohort, family, arm[0])]["gen_bray_curtis"]
            )[0]

    label = "tab:sec331-conditioner-selected"
    lines = [
        r"\begin{table}[!ht]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.08}",
        rf"\caption[{spec.short('Selected batch-residual maps.')}]{{"
        + spec.caption(label,
        r"Selected map by likelihood "
        r"and cohort, minimizing prior-generative Bray--Curtis. LN, LTN, and "
        r"PLN use GL $\lambda=1$; PLN--Tree uses full transition covariance. "
        r"cMD uses 100,000 reads and HMC observed depth. "
        r"Entries are prior generation / posterior reconstruction; minima are "
        r"bold by metric and side of the slash.") + "}",
        rf"\label{{{spec.label(label)}}}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{@{{}}l {cell_columns()}@{{}}}}", r"\toprule",
        *header(["Model"]), r"\midrule",
        r"\multicolumn{1}{@{}l}{\textit{Selected map}} & & & & & \\[-2pt]",
    ]
    map_label = dict(MAPS)
    for family, family_label, _ in FAMILIES:
        vals = [rf"\code{{{map_label[selected[(c, family)]]}}}" for c, _, _ in COHORTS]
        lines.append(family_label + " & " + " & ".join(vals) + ROW_END)

    for m in spec.measures:
        lines += [r"\addlinespace[3pt]", block_title(m)]
        cells, values = [], []
        for family, _, _ in FAMILIES:
            family_cells, family_values = [], []
            for cohort, _, _ in COHORTS:
                row = data[(cohort, family, selected[(cohort, family)])]
                family_cells.append(fmt_pair(row, m))
                family_values.append(pair_values(row, m))
            cells.append(family_cells)
            values.append(family_values)
        bold_pair(cells, values)
        for (_, family_label, _), family_cells in zip(FAMILIES, cells):
            lines.append(family_label + " & " + " & ".join(family_cells) + ROW_END)
        if m.floor is not None:
            lines += [r"\midrule", floor_row(m, [
                [data[(c, f, selected[(c, f)])] for f, _, _ in FAMILIES]
                for c, _, _ in COHORTS], n_lead=1)]
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
    return "\n".join(lines)


def conditioner_grid(data: dict, spec=BC) -> str:
    label = "tab:sec331-conditioner-grid"
    lines = [
        r"{\tiny", r"\setlength{\tabcolsep}{1.8pt}",
        rf"\begin{{longtable}}{{@{{}}ll {cell_columns()}@{{}}}}",
        rf"\caption[{spec.short('Likelihood and batch-map grid.')}]{{"
        + spec.caption(label,
        r"Batch-residual-map grid. "
        r"LN, LTN, and PLN use GL $\lambda=1$; PLN--Tree uses full transition "
        r"covariance; cMD uses 100,000 reads and HMC observed depth. Entries "
        r"are prior generation / posterior reconstruction; "
        r"minima are bold by metric, likelihood, cohort, and side of the slash.")
        + "}" + rf"\label{{{spec.label(label)}}}\\",
        r"\toprule", *header(["Model", r"$g^{u\to z}$"]), r"\midrule", r"\endfirsthead",
        r"\multicolumn{7}{c}{\tablename\ \thetable\ continued}" + ROW_END,
        r"\toprule", *header(["Model", r"$g^{u\to z}$"]), r"\midrule", r"\endhead",
        r"\midrule \multicolumn{7}{r}{\footnotesize continued}" + ROW_END, r"\endfoot",
        r"\bottomrule", r"\endlastfoot",
    ]
    for mi, m in enumerate(spec.measures):
        if mi:
            lines.append(r"\addlinespace[5pt]")
        if spec.b is not None:
            lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{m.title}}}}} \\[1pt]")
        for fi, (family, family_label, _) in enumerate(FAMILIES):
            if fi:
                lines.append(r"\midrule")
            cells, values = [], []
            for batch_map, _ in MAPS:
                row_cells, row_values = [], []
                for cohort, _, _ in COHORTS:
                    row = data[(cohort, family, batch_map)]
                    row_cells.append(fmt_pair(row, m))
                    row_values.append(pair_values(row, m))
                cells.append(row_cells)
                values.append(row_values)
            bold_pair(cells, values)
            for (_, map_label), row_cells in zip(MAPS, cells):
                lines.append(f"{family_label} & {map_label} & " + " & ".join(row_cells) + ROW_END)
        if m.floor is not None:
            lines += [r"\midrule", floor_row(m, [
                [data[(c, f, b)] for f, _, _ in FAMILIES for b, _ in MAPS]
                for c, _, _ in COHORTS], n_lead=2)]
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines)


def main_matrix_path(cohort: str, family: str, covariance: str | None) -> Path:
    middle = family if covariance is None else f"{family}_{covariance}"
    name = f"{cohort}_{middle}_uzmhattn"
    return OUTPUTS / "sec331_100k" / cohort / name / "metrics_paper.json"


def load_main_matrix() -> dict:
    rows = {}
    missing = []
    for cohort, _, _ in COHORTS:
        for family, _, _ in FAMILIES:
            for covariance, _ in COV_ARMS[family]:
                path = main_matrix_path(cohort, family, covariance)
                if path.exists():
                    rows[(cohort, family, covariance)] = read_score(path)
                else:
                    missing.append(path)
    if missing:
        raise SystemExit("missing main-matrix scores:\n" + "\n".join(map(str, missing)))
    if len(rows) != 115:
        raise SystemExit(f"main matrix: {len(rows)} cells, expected 115")
    return rows


def likelihood_table(data: dict, spec=BC) -> str:
    selected = {}
    for cohort, _, _ in COHORTS:
        for family, _, _ in FAMILIES:
            selected[(cohort, family)] = min(
                COV_ARMS[family],
                key=lambda arm: data[(cohort, family, arm[0])]["gen_bray_curtis"],
            )[0]
    label = "tab:sec331-likelihood"
    lines = [
        r"\begin{table}[!ht]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.08}",
        rf"\caption[{spec.short('Likelihood comparison.')}]{{"
        + spec.caption(label,
        r"Likelihood comparison with "
        r"\code{mhattn}. Gaussian covariance minimizes prior-generative "
        r"Bray--Curtis within each likelihood and cohort; cMD uses 100,000 "
        r"reads and HMC observed depth. Entries are prior "
        r"generation / posterior reconstruction; minima are bold by metric "
        r"and side of the slash.") + "}",
        rf"\label{{{spec.label(label)}}}", r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{@{{}}l {cell_columns()}@{{}}}}", r"\toprule",
        *header(["Model"]), r"\midrule",
    ]
    for mi, m in enumerate(spec.measures):
        if mi:
            lines.append(r"\addlinespace[3pt]")
        if spec.b is not None:
            lines.append(block_title(m))
        cells, values = [], []
        for family, _, _ in FAMILIES:
            row_cells, row_values = [], []
            for cohort, _, _ in COHORTS:
                row = data[(cohort, family, selected[(cohort, family)])]
                row_cells.append(fmt_pair(row, m))
                row_values.append(pair_values(row, m))
            cells.append(row_cells)
            values.append(row_values)
        bold_pair(cells, values)
        for (_, family_label, _), row_cells in zip(FAMILIES, cells):
            lines.append(family_label + " & " + " & ".join(row_cells) + ROW_END)
        if m.floor is not None:
            lines += [r"\midrule", floor_row(m, [
                [data[(c, f, selected[(c, f)])] for f, _, _ in FAMILIES]
                for c, _, _ in COHORTS], n_lead=1)]
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
    return "\n".join(lines)


def selected_main_cells(data: dict) -> dict:
    return {
        (cohort, family): min(
            (data[(cohort, family, cov)] for cov, _ in COV_ARMS[family]),
            key=lambda row: row["gen_bray_curtis"],
        )
        for cohort, _, _ in COHORTS
        for family, _, _ in FAMILIES
    }


def batch_table(data: dict, retained: bool = False) -> str:
    selected = selected_main_cells(data)
    if retained:
        short = "Study signal retained relative to raw data."
        caption = (r"Study signal retained relative to raw data: "
                   r"$(\mathrm{Acc}_u-\mathrm{chance})/"
                   r"(\mathrm{Acc}_x-\mathrm{chance})$ and the analogous "
                   r"$\bm z$ ratio. Checkpoints use \code{mhattn}, the "
                   r"selected covariance, and 100,000-read cMD / observed-depth "
                   r"HMC roots. The lowest $\bm u$ ratio is bold.")
        label = "tab:sec331-batch-retained"
        keys = ("batch_retained_u", "batch_retained_z")
    else:
        short = "Cross-validated study-label prediction."
        caption = (r"Cross-validated study-label prediction, "
                   r"$\mathrm{Acc}_u / \mathrm{Acc}_z$. Checkpoints use "
                   r"\code{mhattn}, the selected covariance, and 100,000-read "
                   r"cMD / observed-depth HMC roots. The lowest "
                   r"$\mathrm{Acc}_u$ in each cohort is bold.")
        label = "tab:sec331-batch"
        keys = ("acc_u", "acc_z")
    # The caption already says what is bold.
    caption = " ".join(filter(None, (caption, tm.interval_note().replace(
        "; bold marks the lowest mean", ""))))
    lines = [
        r"\begin{table}[!ht]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{4pt}", rf"\caption[{short}]{{{caption}}}",
        rf"\label{{{label}}}", r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{@{{}}l {cell_columns()}@{{}}}}", r"\toprule",
        *header(["Model"]), r"\midrule",
    ]
    cells, vals = [], []
    for family, _, _ in FAMILIES:
        rc, rv = [], []
        for cohort, _, _ in COHORTS:
            row = selected[(cohort, family)]
            rc.append(tm.value(row, keys[0], 3) + " / " + tm.value(row, keys[1], 3))
            rv.append(row[keys[0]])
        cells.append(rc); vals.append(rv)
    for j in range(len(COHORTS)):
        # The caption bolds the lowest u value, so bold that number alone.
        best = min(range(len(FAMILIES)), key=lambda i: vals[i][j])
        u_text, z_text = cells[best][j].split(" / ")
        cells[best][j] = tm.embolden(u_text) + " / " + z_text
    for (_, family_label, _), rc in zip(FAMILIES, cells):
        lines.append(family_label + " & " + " & ".join(rc) + ROW_END)
    if not retained:
        chance = [selected[(c, "dm")]["chance"] for c, _, _ in COHORTS]
        lines += [r"\midrule", r"\textit{chance} & "
                  + " & ".join(f"{v:.3f}" for v in chance) + ROW_END]
    else:
        accx = [tm.value(selected[(c, "dm")], "acc_x", 3) for c, _, _ in COHORTS]
        chance = [selected[(c, "dm")]["chance"] for c, _, _ in COHORTS]
        lines += [r"\midrule", r"\textit{raw data, $\mathrm{Acc}_x$} & "
                  + " & ".join(accx) + ROW_END,
                  r"\textit{chance} & "
                  + " & ".join(f"{v:.3f}" for v in chance) + ROW_END]
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
    return "\n".join(lines)


def phenotype_table(data: dict) -> str:
    selected = selected_main_cells(data)
    cohorts = COHORTS[:4]
    lines = [
        r"\begin{table}[!ht]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption[Phenotype prediction.]{Cross-validated phenotype balanced "
        r"accuracy, $\mathrm{Acc}_u / \mathrm{Acc}_z$. Phenotypes are not "
        r"model inputs; disease is constant in Healthy, and HMC lacks "
        r"phenotype metadata. Checkpoints use \code{mhattn}, the selected "
        r"covariance, and 100,000-read cMD / observed-depth HMC roots."
        + (" " + tm.interval_note().replace(
            "; bold marks the lowest mean", "") if tm.INTERVALS else "")
        + "}",
        r"\label{tab:sec331-phenotype}", r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l >{\columncolor{cmdtint}}c "
        r">{\columncolor{cmdtint}}c >{\columncolor{cmdtint}}c "
        r">{\columncolor{cmdtint}}c@{}}", r"\toprule",
        r"Model & cMD--4 & cMD--10 & Disease & Healthy \\",
        r"& \multicolumn{4}{>{\columncolor{cmdtint}}c}"
        r"{\footnotesize cMD --- shotgun, species} \\", r"\midrule",
    ]
    for mi, (metric, title) in enumerate((
        ("disease", "Disease"), ("age_category", "Age category"),
        ("gender", "Sex"),
    )):
        if mi:
            lines.append(r"\addlinespace[2pt]")
        lines.append(rf"\multicolumn{{1}}{{@{{}}l}}{{\textit{{{title}}}}} & & & & \\[-2pt]")
        for family, family_label, _ in FAMILIES:
            cells = []
            for cohort, _, _ in cohorts:
                row = selected[(cohort, family)]
                uk, zk = f"phe_{metric}_acc_u", f"phe_{metric}_acc_z"
                if uk not in row or zk not in row:
                    cells.append("---")
                else:
                    cells.append(tm.value(row, uk, 3) + " / " + tm.value(row, zk, 3))
            lines.append(family_label + " & " + " & ".join(cells) + ROW_END)
        chances = []
        for cohort, _, _ in cohorts:
            row = selected[(cohort, "dm")]
            key = f"phe_{metric}_chance"
            chances.append("---" if key not in row else f"{row[key]:.3f}")
        lines.append(r"\textit{chance} & " + " & ".join(chances) + ROW_END)
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
    return "\n".join(lines)


def covariance_grid(data: dict, spec=BC) -> str:
    label = "tab:sec331-covariance-grid"
    lines = [
        # All four measures (and their intervals) need the smaller font and
        # spacing; MMD^2 can be negative, and the minus signs add width.
        r"{\tiny" if spec.combined else r"{\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}" if spec.combined
        else r"\setlength{\tabcolsep}{1.8pt}",
        rf"\begin{{longtable}}{{@{{}}ll {cell_columns()}@{{}}}}",
        rf"\caption[{spec.short('Output-covariance grid.')}]{{"
        + spec.caption(label,
        r"Output-covariance grid with "
        r"\code{mhattn}, 100,000-read cMD roots, and observed-depth HMC roots. "
        r"Entries are prior generation / posterior "
        r"reconstruction; minima are bold by metric, likelihood, cohort, and "
        r"side of the slash. The neural DTM row is a reference from the same "
        r"cohort and split seeds; it does not fit a Gaussian output covariance.") + "}"
        + rf"\label{{{spec.label(label)}}}\\",
        r"\toprule", *header(["Model", r"$\Sigma$"]), r"\midrule", r"\endfirsthead",
        r"\multicolumn{7}{c}{\tablename\ \thetable\ continued}" + ROW_END,
        r"\toprule", *header(["Model", r"$\Sigma$"]), r"\midrule", r"\endhead",
        r"\midrule \multicolumn{7}{r}{\footnotesize continued}" + ROW_END,
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]
    gaussian = [x for x in FAMILIES if x[0] not in ("dm", "dtm")]
    for mi, m in enumerate(spec.measures):
        if mi:
            lines.append(r"\addlinespace[5pt]")
        if spec.b is not None:
            lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{m.title}}}}} \\[1pt]")
        lines.append('DTM & reference & ' + ' & '.join(
            fmt_pair(data[(cohort, 'dtm', None)], m) for cohort, _, _ in COHORTS) + ROW_END)
        lines.append(r'\midrule')
        for fi, (family, family_label, _) in enumerate(gaussian):
            if fi:
                lines.append(r"\midrule")
            cells, values = [], []
            for covariance, cov_label in COV_ARMS[family]:
                row_cells, row_values = [], []
                for cohort, _, _ in COHORTS:
                    row = data[(cohort, family, covariance)]
                    row_cells.append(fmt_pair(row, m))
                    row_values.append(pair_values(row, m))
                cells.append(row_cells)
                values.append(row_values)
            bold_pair(cells, values)
            for (_, cov_label), row_cells in zip(COV_ARMS[family], cells):
                lines.append(f"{family_label} & {cov_label} & "
                             + " & ".join(row_cells) + ROW_END)
        if m.floor is not None:
            lines += [r"\midrule", floor_row(m, [
                [data[(c, f, cov)] for f, _, _ in gaussian for cov, _ in COV_ARMS[f]]
                for c, _, _ in COHORTS], n_lead=2)]
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines)


def root_path(cohort: str, family: str, arm: str) -> Path:
    if family in ("pln", "plntree"):
        root = "sec331_100k_rootdepth_pln"
        cov = "_lowrank"
    else:
        root = "sec331_100k_rootdepth"
        cov = "_glasso1" if family in ("ln", "ltn") else ""
    name = f"{cohort}_{family}{cov}_uzmhattn_N{arm}"
    return (OUTPUTS / root / cohort / name
            / "metrics_paper.json")


def load_rootdepth() -> dict:
    out = {}
    for cohort, _, _ in COHORTS:
        for family in ("dm", "dtm", "ln", "ltn", "pln", "plntree"):
            for arm, _ in ROOT_ARMS:
                if family in ("pln", "plntree") and arm == "poisroot":
                    out[(cohort, family, arm)] = None
                    continue
                path = root_path(cohort, family, arm)
                if not path.exists():
                    raise SystemExit(f"missing root-count score: {path}")
                out[(cohort, family, arm)] = read_score(path)
    live = sum(row is not None for row in out.values())
    if len(out) != 270 or live != 260:
        raise SystemExit(
            f"root count: {len(out)} displayed cells/{live} scores, "
            "expected 270/260"
        )
    return out


def selected_root_table(data: dict, spec=BC) -> str:
    label = "tab:sec331-rootcount-selected"
    lines = [
        r"{\scriptsize" if spec.b is None else r"{\tiny",
        r"\setlength{\tabcolsep}{1.4pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        rf"\begin{{longtable}}{{@{{}}ll {cell_columns()}@{{}}}}",
        rf"\caption[{spec.short('Root-count grid.')}]{{"
        + spec.caption(label,
        r"Complete root-count experiment. Each "
        r"cell gives Bray--Curtis prior / posterior above richness RMSE prior "
        r"/ posterior; all four minima are bold independently within each "
        r"likelihood and cohort. DM/DTM use conjugate forms, LN/LTN use GL "
        r"$\lambda=1$, and PLN/PLN--Tree use rank-8 covariance; all use "
        r"\code{mhattn}. Latent Poisson--LN does not apply to PLN classes.")
        + "}" + rf"\label{{{spec.label(label)}}}\\",
        r"\toprule", *header(["Model", "Count depth"], group_size="tiny"), r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{7}{c}{\tablename\ \thetable\ continued}" + ROW_END,
        r"\toprule", *header(["Model", "Count depth"], group_size="tiny"), r"\midrule",
        r"\endhead",
        r"\midrule \multicolumn{7}{r}{\footnotesize continued}" + ROW_END,
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]
    for family_index, (family, family_label, _) in enumerate(FAMILIES):
        if family_index:
            lines.append(r"\midrule")
        arms = [
            arm for arm in ROOT_ARMS
            if not (family in ("pln", "plntree") and arm[0] == "poisroot")
        ]
        row_data = [
            [data[(cohort, family, arm)] for cohort, _, _ in COHORTS]
            for arm, _ in arms
        ]
        cells = fit_grid(row_data, spec)
        for arm_index, ((_, arm_label), row_cells) in enumerate(zip(arms, cells)):
            # table_style.style_rows pins the row identifiers to the first
            # (Bray--Curtis) line of the stacked result cells.  A subtle rule
            # and extra whitespace then make each count-depth block distinct.
            lines.append(
                f"{family_label} & {arm_label} & "
                + " & ".join(row_cells) + ROW_END
            )
            if arm_index + 1 < len(arms):
                lines.append(
                    r"\arrayrulecolor{gray!28}"
                    r"\specialrule{0.25pt}{2.5pt}{2.5pt}"
                    r"\arrayrulecolor{black}"
                )
    if spec.has_floor:
        # Each count depth is its own bundle, so each gets its own floor.
        lines += [r"\midrule", *fit_floor_rows(spec, [
            (arm_label, [[data.get((c, f, arm)) for f, _, _ in FAMILIES]
                         for c, _, _ in COHORTS])
            for arm, arm_label in ROOT_ARMS])]
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines)


def root_grid(data: dict) -> str:
    root_families = FAMILIES
    lines = [
        r"{\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
        rf"\begin{{longtable}}{{@{{}}ll {cell_columns()}@{{}}}}",
        r"\caption[Root-count grid.]{Complete grid underlying "
        r"Table~\ref{tab:sec331-rootcount-selected}. Entries are "
        r"prior-generative Bray--Curtis / richness RMSE by count-depth "
        r"specification; Bray--Curtis minima are bold. "
        r"LN/LTN use GL $\lambda=1$; PLN/PLN--Tree use rank-8 covariance; all "
        r"use multi-head cross-attention. Inapplicable PLN-class latent "
        r"Poisson--LN arms are omitted.}"
        r"\label{tab:sec331-rootdepth-grid}\\",
        r"\toprule", *header(["Model", "Count depth"]), r"\midrule", r"\endfirsthead",
        r"\multicolumn{7}{c}{\tablename\ \thetable\ continued}" + ROW_END,
        r"\toprule", *header(["Model", "Count depth"]), r"\midrule", r"\endhead",
        r"\midrule \multicolumn{7}{r}{\footnotesize continued}" + ROW_END,
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]
    for fi, (family, label, _) in enumerate(root_families):
        if fi:
            lines.append(r"\midrule")
        texts, vals = [], []
        displayed_arms = [
            arm for arm in ROOT_ARMS
            if not (family in ("pln", "plntree") and arm[0] == "poisroot")
        ]
        for arm, arm_label in displayed_arms:
            row_texts, row_vals = [], []
            for cohort, _, _ in COHORTS:
                row = data[(cohort, family, arm)]
                if row is None:
                    row_texts.append("---")
                    row_vals.append(None)
                else:
                    row_texts.append(
                        f"{row['gen_bray_curtis']:.4f} / "
                        f"{row['gen_richness_rmse']:.2f}"
                    )
                    row_vals.append(row["gen_bray_curtis"])
            texts.append(row_texts); vals.append(row_vals)
        for j in range(len(COHORTS)):
            live = [i for i in range(len(displayed_arms)) if vals[i][j] is not None]
            best = min(live, key=lambda i: vals[i][j])
            texts[best][j] = rf"\best{{{texts[best][j]}}}"
        for (_, arm_label), row_texts in zip(displayed_arms, texts):
            lines.append(f"{label} & {arm_label} & " + " & ".join(row_texts) + ROW_END)
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines)


def poisson_pair_table(data: dict, posterior: bool) -> str:
    title = "posterior reconstruction" if posterior else "prior generation"
    key_bc = "gt_bray_curtis" if posterior else "gen_bray_curtis"
    key_rich = "gt_richness_rmse" if posterior else "gen_richness_rmse"
    lines = [
        r"\begin{table}[!htbp]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\caption[Poisson root-count ablation, {title}.]{{Observed versus "
        rf"latent-Poisson depth under {title}. Entries are Bray--Curtis / "
        r"richness RMSE; pairwise minima are bold. Both models use GL "
        r"$\lambda=1$ and multi-head cross-attention.}",
        rf"\label{{tab:sec331-poisson-{'posterior' if posterior else 'prior'}-grid}}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{@{{}}ll {cell_columns()}@{{}}}}", r"\toprule",
        *header(["Model", "Root count"]), r"\midrule",
    ]
    for fi, (family, label) in enumerate((("ln", "LN"), ("ltn", "LTN"))):
        if fi:
            lines.append(r"\midrule")
        arms = [("real", r"observed $N_n$"),
                ("poisroot", r"latent Poisson $N_n$")]
        cells, vals = [], []
        for arm, _ in arms:
            rc, rv = [], []
            for cohort, _, _ in COHORTS:
                row = data[(cohort, family, arm)]
                rc.append(f"{row[key_bc]:.4f} / {row[key_rich]:.2f}")
                rv.append((row[key_bc], row[key_rich]))
            cells.append(rc); vals.append(rv)
        bold_pair(cells, vals)
        for (_, arm_label), rc in zip(arms, cells):
            lines.append(f"{label} & {arm_label} & " + " & ".join(rc) + ROW_END)
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
    return "\n".join(lines)


def load_rarefaction() -> dict:
    out = {}
    for cohort, _, _ in COHORTS:
        for family in ("pln", "plntree"):
            for arm, _ in RAREF_ARMS:
                name = f"{cohort}_{family}_lowrank_uzmhattn_raref{arm}"
                path = (OUTPUTS / "sec331_100k_raref" / cohort / name
                        / "metrics_paper.json")
                if not path.exists():
                    raise SystemExit(f"missing rarefaction score: {path}")
                out[(cohort, family, arm)] = read_score(path)
    if len(out) != 40:
        raise SystemExit(f"rarefaction: {len(out)} cells, expected 40")
    return out


def rarefaction_grid(data: dict, spec=BC) -> str:
    table_label = "tab:sec331-rarefaction-grid"
    lines = [
        r"{\scriptsize" if spec.b is None else r"{\tiny",
        r"\setlength{\tabcolsep}{1.4pt}",
        rf"\begin{{longtable}}{{@{{}}ll {cell_columns()}@{{}}}}",
        rf"\caption[{spec.short('PLN rarefaction grid.')}]{{"
        + spec.caption(table_label,
        r"Per-row rarefaction. Each cell gives "
        r"Bray--Curtis prior / posterior above richness RMSE prior / posterior; "
        r"all four minima are bold independently. Fractions multiply observed "
        r"depth. Both models use rank-8 covariance and \code{mhattn}.")
        + "}" + rf"\label{{{spec.label(table_label)}}}\\",
        r"\toprule", *header(["Model", "Retained depth"]), r"\midrule", r"\endfirsthead",
        r"\multicolumn{7}{c}{\tablename\ \thetable\ continued}" + ROW_END,
        r"\toprule", *header(["Model", "Retained depth"]), r"\midrule", r"\endhead",
        r"\midrule \multicolumn{7}{r}{\footnotesize continued}" + ROW_END,
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]
    for fi, (family, label) in enumerate((("pln", "PLN"), ("plntree", "PLN--Tree"))):
        if fi:
            lines.append(r"\midrule")
        row_data = []
        for arm, arm_label in RAREF_ARMS:
            row_data.append([
                data[(cohort, family, arm)] for cohort, _, _ in COHORTS
            ])
        texts = fit_grid(row_data, spec)
        for (_, arm_label), rc in zip(RAREF_ARMS, texts):
            lines.append(f"{label} & {arm_label} & " + " & ".join(rc) + ROW_END)
    if spec.has_floor:
        # Each rarefaction fraction is its own bundle, so each gets its own floor.
        lines += [r"\midrule", *fit_floor_rows(spec, [
            (arm_label, [[data[(c, f, arm)] for f in ("pln", "plntree")]
                         for c, _, _ in COHORTS])
            for arm, arm_label in RAREF_ARMS])]
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines)


def prior_table(spec=BC) -> str:
    data = {}
    missing = set()
    cohorts = FOLLOWUP_COHORTS
    for cohort, _, _ in cohorts:
        for family, _, _ in FAMILIES:
            for root, arm, _, _ in PRIOR_ARMS:
                name = f"{cohort}_{family}_{arm}"
                key = (cohort, family, root, arm)
                if root == "sec331_latent":
                    data[key] = latent_score(cohort, name)
                else:
                    path = (OUTPUTS / root / cohort / name
                            / "metrics_paper.json")
                    data[key] = read_score(path) if path.exists() else None
                if data[key] is None:
                    missing.add(key)

    table_label = "tab:sec331-prior"
    lines = [
        r"{\scriptsize", r"\setlength{\tabcolsep}{1.2pt}",
        rf"\begin{{longtable}}{{@{{}}ll {cell_columns(cohorts)}@{{}}}}",
        rf"\caption[{spec.short('Latent-prior comparison.')}]{{"
        + spec.caption(table_label,
        r"Gaussian and dimension-10 "
        r"Dirichlet priors for jointly submitted cohorts. Each cell gives "
        r"Bray--Curtis prior / posterior above richness RMSE prior / posterior; "
        r"all four minima are bold independently within each latent family. "
        r"Gaussian references use the simplest configuration within 10\% of "
        r"the best promotion score, retaining its batch-residual map and "
        r"covariance; cMD uses 100,000 reads and HMC observed depth. A dash "
        r"marks a missing score.")
        + "}" + rf"\label{{{spec.label(table_label)}}}\\",
        r"\toprule", *header(["Model", "Prior"], cohorts), r"\midrule", r"\endfirsthead",
        rf"\multicolumn{{{2 + len(cohorts)}}}{{c}}{{\tablename\ \thetable\ continued}}" + ROW_END,
        r"\toprule", *header(["Model", "Prior"], cohorts), r"\midrule", r"\endhead",
        rf"\midrule \multicolumn{{{2 + len(cohorts)}}}{{r}}{{\footnotesize continued}}" + ROW_END,
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]
    for fi, (family, family_label, _) in enumerate(FAMILIES):
        if fi:
            lines.append(r"\midrule")
        row_data = []
        for root, arm, _, _ in PRIOR_ARMS:
            row_data.append([
                data[(cohort, family, root, arm)] for cohort, _, _ in cohorts
            ])
        masks = [[[False] * len(spec.keys) for _ in row] for row in row_data]
        for j in range(len(cohorts)):
            for latent_family in ("Gaussian", "Dirichlet"):
                live = [
                    i for i, (_, _, _, group) in enumerate(PRIOR_ARMS)
                    if group == latent_family and row_data[i][j] is not None
                ]
                for metric_index, key in enumerate(spec.keys):
                    have = [i for i in live if row_data[i][j].get(key) is not None]
                    if not have:
                        continue
                    best = min(row_data[i][j][key] for i in have)
                    for i in have:
                        if row_data[i][j][key] == best:
                            masks[i][j][metric_index] = True
        cells = [
            [fmt_fit(row, tuple(mask), spec) for row, mask in zip(rows, row_masks)]
            for rows, row_masks in zip(row_data, masks)
        ]
        for (_, _, arm_label, _), row_cells in zip(PRIOR_ARMS, cells):
            lines.append(f"{family_label} & {arm_label} & " + " & ".join(row_cells) + ROW_END)
    if spec.has_floor:
        lines += [r"\midrule", *fit_floor_rows(spec, [
            (arm_label, [[data[(c, f, root, arm)] for f, _, _ in FAMILIES]
                         for c, _, _ in cohorts])
            for root, arm, arm_label, _ in PRIOR_ARMS])]
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines)


def hetero_status_table(main: dict, spec=BC) -> str:
    cohorts = FOLLOWUP_COHORTS
    table_label = "tab:sec331-hetero-grid"
    lines = [
        r"{\scriptsize" if spec.b is None else r"{\tiny",
        r"\setlength{\tabcolsep}{1.8pt}",
        rf"\begin{{longtable}}{{@{{}}lll {cell_columns(cohorts)}@{{}}}}",
        rf"\caption[{spec.short('Heteroscedastic covariance grid.')}]{{"
        + spec.caption(table_label,
        r"Constant versus "
        r"sample-dependent covariance for LN and LTN with \code{mhattn}. "
        r"cMD uses 100,000 reads and HMC observed depth. "
        r"Entries are prior generation / posterior reconstruction; pairwise "
        r"minima are bold. Only submitted cohorts are shown; HMC full "
        r"covariance was not run. The neural DTM reference uses the same "
        r"cohort and split seeds and has beta-binomial output noise.")
        + "}" + rf"\label{{{spec.label(table_label)}}}\\",
        r"\toprule", *header(["Model", "Covariance form", "Structure"], cohorts),
        r"\midrule", r"\endfirsthead",
        rf"\multicolumn{{{3 + len(cohorts)}}}{{c}}{{\tablename\ \thetable\ continued}} \\",
        r"\toprule", *header(["Model", "Covariance form", "Structure"], cohorts),
        r"\midrule", r"\endhead",
        rf"\midrule \multicolumn{{{3 + len(cohorts)}}}{{r}}{{\footnotesize continued}} \\",
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]

    def hetero_cell(cohort: str, family: str, cov: str) -> dict | None:
        name = f"{cohort}_{family}_{cov}_het"
        path = (OUTPUTS / "sec331_100k_hetero" / cohort / name
                / "metrics_paper.json")
        if path.exists():
            return read_score(path)
        return None

    for mi, m in enumerate(spec.measures):
        keys = (m.gen, m.gt)
        shown_rows = [[] for _ in cohorts]          # for the floor row
        if mi:
            lines.append(r"\addlinespace[5pt]")
        if spec.b is not None:
            lines.append(
                rf"\multicolumn{{{3 + len(cohorts)}}}{{@{{}}l}}"
                rf"{{\textit{{{m.title}}}}} \\[1pt]"
            )
        lines.append('DTM & beta-binomial & neural reference & ' + ' & '.join(
            fmt_pair(main[(cohort, 'dtm', None)], m) for cohort, _, _ in cohorts) + ROW_END)
        lines.append(r'\midrule')
        for fi, (family, family_label) in enumerate((("ln", "LN"), ("ltn", "LTN"))):
            if fi:
                lines.append(r"\midrule")
            for ci, (cov, cov_label) in enumerate(COV_ARMS[family][:3]):
                if ci:
                    lines.append(r"\addlinespace[2pt]")
                constant, varying = [], []
                for j, (cohort, _, _) in enumerate(cohorts):
                    main_row = main[(cohort, family, cov)]
                    hetero_row = hetero_cell(cohort, family, cov)
                    shown_rows[j] += [main_row, hetero_row]
                    constant_cell = fmt_pair(main_row, m)
                    varying_cell = (fmt_pair(hetero_row, m)
                                    if hetero_row is not None else "---")
                    if hetero_row is not None:
                        main_parts = constant_cell.split(" / ")
                        hetero_parts = varying_cell.split(" / ")
                        for side, key in enumerate(keys):
                            if main_row.get(key) is None or hetero_row.get(key) is None:
                                continue
                            if main_row[key] <= hetero_row[key]:
                                main_parts[side] = tm.embolden(main_parts[side])
                            if hetero_row[key] <= main_row[key]:
                                hetero_parts[side] = tm.embolden(hetero_parts[side])
                        constant_cell = " / ".join(main_parts)
                        varying_cell = " / ".join(hetero_parts)
                    constant.append(constant_cell)
                    varying.append(varying_cell)
                lines.append(f"{family_label} & {cov_label} & constant & "
                             + " & ".join(constant) + ROW_END)
                lines.append(rf"{family_label} & {cov_label} & $\Sigma(\bm z_n)$ & "
                             + " & ".join(varying) + ROW_END)
        if m.floor is not None:
            lines += [r"\midrule", floor_row(m, shown_rows, n_lead=3)]
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines)


def latent_status_table(kind: str, spec=BC) -> str:
    captions = {
        "loss": ("Loss-function comparison.", "Loss-function comparison",
                 "tab:sec331-loss"),
        "prior": ("Fitted-prior comparison.", "Fitted-prior comparison",
                  "tab:sec331-prior"),
        "amort": ("Random-effect amortization.", "Random-effect amortization",
                  "tab:sec331-amort"),
    }
    short, title, label = captions[kind]
    arms = LOSS_ARMS if kind == "loss" else AMORT_ARMS
    cohorts = FOLLOWUP_COHORTS
    data = {}
    for cohort, _, _ in cohorts:
        for family, _, _ in FAMILIES:
            for arm, _ in arms:
                name = f"{cohort}_{family}_{arm}"
                data[(cohort, family, arm)] = latent_score(cohort, name)
    lines = [
        r"{\scriptsize", r"\setlength{\tabcolsep}{3.2pt}",
        rf"\begin{{longtable}}{{@{{}}ll {cell_columns(cohorts)}@{{}}}}",
        rf"\caption[{spec.short(short)}]{{"
        + spec.caption(label,
        rf"{title} for promoted references: the simplest "
        r"configuration within 10\% of the best prior-generative "
        r"Bray--Curtis. The batch-residual map and covariance follow each "
        r"promoted reference; cMD uses 100,000 reads and HMC observed depth. "
        r"Each cell gives Bray--Curtis prior / posterior above richness RMSE "
        r"prior / posterior; all four minima are bold independently. "
        r"Only submitted cohorts are shown.")
        + "}" + rf"\label{{{spec.label(label)}}}\\",
        r"\toprule", *header(["Model", "Arm"], cohorts), r"\midrule", r"\endfirsthead",
        rf"\multicolumn{{{2 + len(cohorts)}}}{{c}}{{\tablename\ \thetable\ continued}}" + ROW_END,
        r"\toprule", *header(["Model", "Arm"], cohorts), r"\midrule", r"\endhead",
        rf"\midrule \multicolumn{{{2 + len(cohorts)}}}{{r}}{{\footnotesize continued}}" + ROW_END,
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ]
    for fi, (family, family_label, _) in enumerate(FAMILIES):
        if fi:
            lines.append(r"\midrule")
        row_data = []
        for arm, _ in arms:
            row_data.append([
                data[(cohort, family, arm)] for cohort, _, _ in cohorts
            ])
        cells = fit_grid(row_data, spec)
        for (_, arm_label), row_cells in zip(arms, cells):
            lines.append(f"{family_label} & {arm_label} & "
                         + " & ".join(row_cells) + ROW_END)
    if spec.has_floor:
        lines += [r"\midrule", *fit_floor_rows(spec, [
            (arm_label, [[data[(c, f, arm)] for f, _, _ in FAMILIES]
                         for c, _, _ in cohorts])
            for arm, arm_label in arms])]
    lines += [r"\end{longtable}", "}"]
    return "\n".join(lines)


def holdout_seed_table(data: dict) -> str:
    """Seed spread of the selected main-matrix cells: mean +/- sd over the
    replicate seeds of prior and posterior Bray--Curtis on the test rows."""
    selected = selected_main_cells(data)
    seeds = sorted({r.get("n_seeds") for r in selected.values()})
    lines = [
        r"\begin{table}[!ht]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption[Seed variability of held-out scores.]{Held-out Bray--Curtis "
        r"of the cells in Table~\ref{tab:sec331-likelihood}, mean $\pm$ standard "
        r"deviation over " + "/".join(str(s) for s in seeds) + r" replicate "
        r"seeds, each with its own 70/30 study-stratified split and training "
        r"draw. Prior generation above posterior reconstruction; both are "
        r"computed on the test rows only.}",
        r"\label{tab:sec331-holdout-seeds}", r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{@{{}}l {cell_columns()}@{{}}}}", r"\toprule",
        *header(["Model"]), r"\midrule",
    ]
    for family, family_label, _ in FAMILIES:
        cells = []
        for cohort, _, _ in COHORTS:
            row = selected[(cohort, family)]
            pair = [f"{row[k]:.4f}$\\pm${row.get(k + '_sd', float('nan')):.4f}"
                    for k in ("gen_bray_curtis", "gt_bray_curtis")]
            cells.append(r"\shortstack{" + pair[0] + r"\\" + pair[1] + "}")
        lines.append(family_label + " & " + " & ".join(cells) + ROW_END)
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
    return "\n".join(lines)


def main() -> None:
    global OUTPUTS, OUT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", action="store_true",
                    help="render the five-seed test-set means instead")
    ap.add_argument("--out", default=None, help="override the output directory")
    ap.add_argument("--score-root", default=None,
                    help="override the aggregated score root, e.g. an RCC rerun")
    ap.add_argument("--no-intervals", action="store_true",
                    help="--holdout: print seed means without their 95%% intervals")
    args = ap.parse_args()
    if args.holdout:
        import render_extended_results as rx
        OUTPUTS = rx.OUTPUTS = HOLDOUT_OUTPUTS
        OUT = HOLDOUT_OUT
        tm.INTERVALS = not args.no_intervals
    if args.out:
        OUT = ROOT / args.out
    if args.score_root:
        import render_extended_results as rx
        OUTPUTS = rx.OUTPUTS = ROOT / args.score_root
    OUT.mkdir(parents=True, exist_ok=True)
    main_matrix = load_main_matrix()
    conditioner = load_conditioner()
    rootdepth = load_rootdepth()
    rarefaction = load_rarefaction()
    temperature = load_temperature()

    # Every comparison table shows all four measures (table_metrics.ALL):
    # Bray--Curtis, richness RMSE, off-diagonal covariance and MMD^2, under the
    # original file name and label. Until 2026-11-01 covariance and MMD^2 sat
    # in separate <name>_cov.tex / <name>_mmd.tex twins.
    combined = {
        "sec331_likelihood.tex": lambda sp: likelihood_table(main_matrix, sp),
        "sec331_covariance_grid.tex": lambda sp: covariance_grid(main_matrix, sp),
        "sec331_conditioner_selected.tex":
            lambda sp: selected_conditioner_table(conditioner, sp),
        "sec331_conditioner_grid.tex": lambda sp: conditioner_grid(conditioner, sp),
        "sec331_hetero_status.tex": lambda sp: hetero_status_table(main_matrix, sp),
        "sec331_rootcount_selected.tex": lambda sp: selected_root_table(rootdepth, sp),
        "sec331_rarefaction_grid.tex": lambda sp: rarefaction_grid(rarefaction, sp),
        "sec331_loss_status.tex": lambda sp: latent_status_table("loss", sp),
        "sec331_prior_status.tex": lambda sp: prior_table(sp),
        "sec331_amort_status.tex": lambda sp: latent_status_table("amort", sp),
        "sec331_temperature.tex": lambda sp: table_temperature_summary(temperature, sp),
        "sec331_temperature_grid.tex": lambda sp: table_temperature_grid(temperature, sp),
    }
    files = {
        "sec331_batch.tex": batch_table(main_matrix),
        "sec331_batch_retained.tex": batch_table(main_matrix, True),
        "sec331_phenotype.tex": phenotype_table(main_matrix),
        "sec331_rootdepth_grid.tex": root_grid(rootdepth),
        "sec331_poisson_prior.tex": poisson_pair_table(rootdepth, False),
        "sec331_poisson_posterior.tex": poisson_pair_table(rootdepth, True),
    }
    if args.holdout:
        files["sec331_holdout_seeds.tex"] = holdout_seed_table(main_matrix)
    for name, body in files.items():
        path = OUT / name
        path.write_text("% Generated by experiments/render_current_ch3_tables.py.\n" + apply_captions(style_rows(unstack(body))) + "\n")
        print(f"wrote {path.relative_to(ROOT)}")
    # Five-cohort grids whose cells carry four measures with their intervals
    # are wider than a portrait page even in \tiny; they go on landscape pages
    # (pdflscape, loaded by thesis.tex).
    landscape = {"sec331_covariance_grid.tex",
                 "sec331_conditioner_grid.tex", "sec331_rootcount_selected.tex",
                 "sec331_rarefaction_grid.tex", "sec331_temperature.tex",
                 "sec331_temperature_grid.tex"} if tm.INTERVALS else set()
    for name, render in combined.items():
        tm.reset_shown()
        body = render(tm.ALL)
        if name in landscape:
            body = "\\begin{landscape}\n" + body.rstrip("\n") + "\n\\end{landscape}"
        path = OUT / name
        path.write_text("% Generated by experiments/render_current_ch3_tables.py "
                        f"(all four measures; {tm.shown()} values shown).\n"
                        + apply_captions(style_rows(unstack(body))) + "\n")
        print(f"wrote {path.relative_to(ROOT)} ({tm.shown()} values)")
        # The superseded single-measure twins must not linger next to it.
        for spec in tm.TWINS:
            twin = OUT / spec.filename(name)
            if twin.exists():
                twin.unlink()
                print(f"removed superseded {twin.relative_to(ROOT)}")
    if tm.stale():
        print(f"ignored {tm.stale()} extra-score sets computed under an earlier "
              f"measure (current: {tm.COV_MEASURE}, {tm.MMD_MEASURE})")
    if tm.INTERVALS:
        print(f"95% intervals over seeds; seed counts seen: {sorted(tm.seeds_seen)}")
    n_temperature_scores = sum(len(per) for per in temperature.values())
    print("main 115/115; conditioner 180/180; root 260/260; rarefaction 40/40; "
          f"temperature {len(temperature)}/115 cells and "
          f"{n_temperature_scores}/575 scores; prior table rendered from available scores")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Render every sweep that is scored on disk but not in the main sec-3.3.1 tables.

Writes two files:

  thesis_assets/sec331_temperature.tex      main text, section 3.3.1 summary
  thesis_assets/sec331_appendix_extra.tex   appendix, the full grids

Covered here: the tail-temperature arms (a GENERATION-time re-score of the main
matrix -- same checkpoints, no retraining), the loss/prior/amortization
follow-up sweep (``outputs/sec331_latent``) and the heteroscedastic-covariance
sweep (``outputs/sec331_hetero``).  The main matrix and the root-count grid are
rendered by ``render_thesis_results.py`` and are not repeated.

Family->root follows that script: the paper-faithful PLN families live under
``outputs/sec331_pln``; the same names under ``outputs/sec331`` are
pre-2026-09-08 Poisson-start LN/LTN aliases.

Unlike the main renderer this one TOLERATES missing cells -- the follow-up
sweeps are incomplete (25 of 216 latent cells, 2 of 18 hetero cells) -- and
prints an em-dash, reporting the shortfall in each caption rather than raising.
"""
from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

import table_metrics as tm
from table_metrics import BC, fit_floor_rows, floor_row, num, with_cov

ROOT = Path(__file__).resolve().parent.parent
#: Where the loaders read scores; render_current_ch3_tables --holdout repoints it.
OUTPUTS = ROOT / "outputs"
TEMP_OUT = ROOT / "thesis_assets" / "sec331_temperature.tex"
APPX_OUT = ROOT / "thesis_assets" / "sec331_appendix_extra.tex"

PROVENANCE_BASE = (0, 30, 200, 1.0, 0.001)
PROVENANCE_TEMP = (0, 30, 500, 1.0, 0.001)
TEMP_ROOT = "sec331_100k"

COHORTS5 = [("combined4", "cMD--4", "cmd"),
            ("combined10", "cMD--10", "cmd"),
            ("disease_nonnewborn", "Disease", "cmd"),
            ("healthy_nonnewborn", "Healthy", "cmd"),
            ("hmc_qc", "HMC", "hmc")]
COHORTS3 = [("combined4", "cMD--4", "cmd"),
            ("healthy_nonnewborn", "Healthy", "cmd"),
            ("hmc_qc", "HMC", "hmc")]

FAMILIES = [("dm", "DM", "sec331"), ("dtm", "DTM", "sec331"),
            ("ln", "LN", "sec331"), ("ltn", "LTN", "sec331"),
            ("pln", "PLN", "sec331_pln"), ("plntree", "PLN--Tree", "sec331_pln")]
FAMROOT = {f: r for f, _, r in FAMILIES}

COV_LABEL = {None: "n/a (conjugate)", "diag": "diagonal",
             "lowrank": "low-rank ($r=8$)", "full": "full",
             "glasso1": r"GL $\lambda=1$", "glasso10": r"GL $\lambda=10$",
             "glasso100": r"GL $\lambda=100$"}
N_COV = {"dm": 1, "dtm": 1, "ln": 6, "ltn": 6, "pln": 6, "plntree": 3}

TEMP_SETTINGS = [("", r"Baseline ($T=1$)", (1.0, 0.001)),
                 ("_T0.5_c0.001", r"$0.5/10^{-3}$", (0.5, 0.001)),
                 ("_T0.3_c0.001", r"$0.3/10^{-3}$", (0.3, 0.001)),
                 ("_T0.5_c0.01", r"$0.5/10^{-2}$", (0.5, 0.01)),
                 ("_T0.3_c0.01", r"$0.3/10^{-2}$", (0.3, 0.01))]

OBJECTIVE_ARMS = [("base", "control (plain ELBO, linear)"),
                  ("mrvi0p1", r"$\lambda_z=0.1$"), ("mrvi1", r"$\lambda_z=1$"),
                  ("mrvi10", r"$\lambda_z=10$"),
                  ("betaconst", r"$\beta$ constant"),
                  ("betasig", r"$\beta$ sigmoid"),
                  ("betacyc", r"$\beta$ cyclical")]
PRIOR_ARMS = [("base", r"$\mathcal N(\bm 0,\bm I)$"),
              ("ugauss", "learned Gaussian"),
              ("umog10", "mixture, $K=10$"), ("vamp", "VampPrior, $K=100$")]
AMORT_ARMS = [("base", "deterministic control"),
              ("amortmlp", "MLP-direct"),
              ("amortuz", r"$u\!\to\!z$ conditioner")]

MAIN_RE = re.compile(r"^(?P<family>plntree|pln|ltn|ln|dtm|dm)"
                     r"(?:_(?P<cov>diag|lowrank|full|glasso[\d.]+))?"
                     r"_uz(?P<uz>[a-z0-9]+)$")


# ── loading ──────────────────────────────────────────────────────────────────

def _read(path: Path, provenance) -> dict:
    row = json.loads(path.read_text())
    got = (row.get("eval_seed"), row.get("m_draws"), row.get("cap_per_batch"),
           row.get("tail_temp"), row.get("tail_cutoff"))
    if got != provenance:
        raise SystemExit(f"{path}: evaluation provenance {got} != {provenance}")
    return with_cov(row, path)


def load_temperature() -> dict:
    """{(cohort, family, cov): {tag: row}} over the mhattn slice."""
    out: dict = {}
    for cohort, _, _ in COHORTS5:
        for family, _, _root in FAMILIES:
            for d in sorted((OUTPUTS / TEMP_ROOT / cohort).glob("*")):
                m = MAIN_RE.fullmatch(d.name[len(cohort) + 1:]) if d.is_dir() else None
                if m is None or m.group("family") != family \
                        or m.group("uz") != "mhattn":
                    continue
                per = {}
                for tag, _, (t, c) in TEMP_SETTINGS:
                    p = d / f"metrics_paper{tag}.json"
                    if p.exists():
                        per[tag] = _read(p, (PROVENANCE_TEMP[0],
                                             PROVENANCE_TEMP[1],
                                             PROVENANCE_TEMP[2], t, c))
                        per[tag]["_src"] = p      # finds the per-seed scores
                if per:
                    out[(cohort, family, m.group("cov"))] = per
    return out


def _seed_rows(row: dict, tag: str) -> dict[int, dict]:
    """The per-seed held-out scores behind one seed-mean row, by seed.

    A seed-mean row under outputs/holdout/_mean/<root>/<cohort>/<run> averages
    outputs/holdout/s<seed>/<root>/<cohort>/<run>/metrics_paper_test<tag>.json.
    """
    src = row["_src"]
    rel = src.parent.relative_to(OUTPUTS)
    t, c = next(tc for tg, _, tc in TEMP_SETTINGS if tg == tag)
    prov = (PROVENANCE_TEMP[0], PROVENANCE_TEMP[1], PROVENANCE_TEMP[2], t, c)
    return {s: _read(OUTPUTS.parent / f"s{s}" / rel
                     / f"metrics_paper_test{tag}.json", prov)
            for s in row["seeds"]}


def _seed_median_row(rows: list[dict], tag: str, keys) -> dict:
    """Median over covariance cells taken WITHIN each seed, then the mean and
    sd of those medians over seeds -- a median of seed means has no seed
    spread to build an interval from."""
    per_cell = [_seed_rows(r, tag) for r in rows]
    seeds = sorted(set.intersection(*(set(p) for p in per_cell)))
    out: dict = {"n_seeds": len(seeds)}
    for key in keys:
        meds = [st.median(have) for s in seeds
                if (have := [p[s][key] for p in per_cell
                             if p[s].get(key) is not None])]
        if meds and len(meds) == len(seeds):
            out[key] = st.mean(meds)
            if len(meds) > 1:
                out[key + "_sd"] = st.stdev(meds)
    return out


def load_arm_sweep(root: str, suffix: str = "") -> dict:
    """{(cohort, family, arm): row} for the run-name form <cohort>_<fam>_<arm>."""
    out: dict = {}
    base = OUTPUTS / root
    for d in sorted(base.glob("*/*")):
        p = d / "metrics_paper.json"
        if not p.exists():
            continue
        cohort = d.parent.name
        stem = d.name[len(cohort) + 1:]
        if suffix and stem.endswith(suffix):
            stem = stem[: -len(suffix)]
        for family, _, _ in sorted(FAMILIES, key=lambda f: -len(f[0])):
            if stem.startswith(family + "_"):
                out[(cohort, family, stem[len(family) + 1:])] = _read(
                    p, PROVENANCE_BASE)
                break
    return out


# ── shared table scaffolding (matches sec331_extended_results.tex) ───────────

def _spec(cohorts, lead: str) -> str:
    cells = " ".join(
        (r">{\columncolor{cmdtint}}c" if src == "cmd"
         else r"!{\color{gray!45}\vrule} >{\columncolor{hmctint}}c")
        for _, _, src in cohorts)
    return r"@{}" + lead + " " + cells + r"@{}"


def _header(cohorts, lead_cells: list[str]) -> list[str]:
    n_cmd = sum(1 for _, _, s in cohorts if s == "cmd")
    lead = " & ".join(lead_cells)
    blank = " &" * len(lead_cells)
    return [
        lead + " & " + " & ".join(lab for _, lab, _ in cohorts)
        + r" \\",
        blank + rf" \multicolumn{{{n_cmd}}}{{>{{\columncolor{{cmdtint}}}}c"
        r"!{\color{gray!45}\vrule}}{\footnotesize cMD --- shotgun, species}"
        r" & \multicolumn{1}{>{\columncolor{hmctint}}c}"
        r"{\footnotesize HMC --- 16S, genus} \\",
    ]


def longtable(rows: list[str], *, cohorts, lead_cells, caption: str,
              short: str, label: str, font_size: str = "scriptsize",
              tabcolsep: str = "3.2pt") -> str:
    ncol = len(lead_cells) + len(cohorts)
    head = _header(cohorts, lead_cells)
    return "\n".join([
        rf"{{\{font_size}", rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}",
        rf"\begin{{longtable}}{{{_spec(cohorts, 'l' * len(lead_cells))}}}",
        rf"\caption[{short}]{{{caption}}}\label{{{label}}}\\",
        r"\toprule", *head, r"\midrule", r"\endfirsthead",
        rf"\multicolumn{{{ncol}}}{{c}}{{\tablename\ \thetable\ continued}} \\",
        r"\toprule", *head, r"\midrule", r"\endhead",
        rf"\midrule \multicolumn{{{ncol}}}{{r}}{{\footnotesize continued}} \\",
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
        *rows, r"\end{longtable}", "}", "",
    ])


def fmt(v, digits: int) -> str:
    return "---" if v is None else f"{float(v):.{digits}f}"


def pair(row, digits=(4, 1)) -> str:
    if row is None:
        return "---"
    return (f"{row['gen_bray_curtis']:.{digits[0]}f} / "
            f"{row['gen_richness_rmse']:.{digits[1]}f}")


def bold_min(cells: list[str], vals: list) -> list[str]:
    """Bold the best of a ROW -- only valid when the columns are comparable."""
    live = [i for i, v in enumerate(vals) if v is not None]
    if not live:
        return cells
    b = min(live, key=lambda i: vals[i])
    cells[b] = rf"\best{{{cells[b]}}}"
    return cells


def emit_block(labels: list[str], texts: list[list[str]],
               vals: list[list]) -> list[str]:
    """Rows of one family block, bolding the best entry DOWN each cohort column.

    Cohorts are different datasets, so a row minimum across them is
    meaningless; what a reader wants is the best arm within each cohort.
    """
    for j in range(len(vals[0])):
        live = [i for i in range(len(vals)) if vals[i][j] is not None]
        if live:
            b = min(live, key=lambda i: vals[i][j])
            texts[b][j] = rf"\best{{{texts[b][j]}}}"
    return [lab + " & " + " & ".join(t) + r" \\"
            for lab, t in zip(labels, texts)]


FIT_KEYS = ("gen_bray_curtis", "gt_bray_curtis",
            "gen_richness_rmse", "gt_richness_rmse")


def fit_text(row: dict, bold=None, spec=BC) -> str:
    bold = bold or (False,) * len(spec.keys)
    texts = [tm.value(row, key, d) for key, d in zip(spec.keys, spec.digits)]
    texts = [tm.embolden(text) if flag else text
             for text, flag in zip(texts, bold)]
    lines = [texts[i] + " / " + texts[i + 1] for i in range(0, len(texts), 2)]
    if len(lines) == 1:
        return lines[0]
    return r"\shortstack{" + r"\\".join(lines) + "}"


def arrow_fit_text(before, after, bold=(False, False, False, False)) -> str:
    before_text = [f"{before[0]:.4f}", f"{before[1]:.4f}",
                   f"{before[2]:.2f}", f"{before[3]:.2f}"]
    after_text = [f"{after[0]:.4f}", f"{after[1]:.4f}",
                  f"{after[2]:.2f}", f"{after[3]:.2f}"]
    after_text = [rf"\best{{{text}}}" if flag else text
                  for text, flag in zip(after_text, bold)]
    arrows = [a + r"$\to$" + b for a, b in zip(before_text, after_text)]
    return (r"\shortstack{" + arrows[0] + " / " + arrows[1]
            + r"\\" + arrows[2] + " / " + arrows[3] + "}")


# ── the tables ───────────────────────────────────────────────────────────────

def table_temperature_summary(temp: dict, spec=BC) -> str:
    rows = []
    for fi, (family, family_label, _) in enumerate(FAMILIES):
        if fi:
            rows.append(r"\midrule")
        texts: list[list[str]] = []
        values: list[list[tuple[float, float, float, float] | None]] = []
        fit_rows: list[list[dict | None]] = []
        for tag, _, _ in TEMP_SETTINGS:
            row_texts, row_values, row_fits = [], [], []
            for cohort, _, _ in COHORTS5:
                available = [
                    per[tag]
                    for (cell_cohort, cell_family, _), per in temp.items()
                    if cell_cohort == cohort and cell_family == family and tag in per
                ]
                if not available:
                    row_texts.append("---")
                    row_values.append(None)
                    row_fits.append(None)
                    continue
                if tm.INTERVALS:
                    fit_row = _seed_median_row(available, tag, spec.keys)
                else:
                    fit_row = {
                        key: st.median(have)
                        for key in spec.keys
                        if (have := [row[key] for row in available
                                     if row.get(key) is not None])}
                fit = tuple(fit_row.get(key) for key in spec.keys)
                if all(v is None for v in fit):
                    row_texts.append("---")
                    row_values.append(None)
                    row_fits.append(None)
                    continue
                row_texts.append("")
                row_values.append(fit)
                row_fits.append(fit_row)
            texts.append(row_texts)
            values.append(row_values)
            fit_rows.append(row_fits)

        # Temperature settings are comparable within a likelihood/cohort;
        # bold each displayed fit measure independently.
        for j in range(len(COHORTS5)):
            live = [i for i in range(len(TEMP_SETTINGS)) if values[i][j] is not None]
            if not live:
                continue
            best = [min((values[i][j][k] for i in live
                         if values[i][j][k] is not None), default=None)
                    for k in range(len(spec.keys))]
            for i in live:
                fit = values[i][j]
                texts[i][j] = fit_text(
                    fit_rows[i][j], tuple(fit[k] is not None and fit[k] == best[k]
                                          for k in range(len(spec.keys))), spec
                )

        for (_, setting_label, _), row_texts in zip(TEMP_SETTINGS, texts):
            rows.append(f"{family_label} & {setting_label} & "
                        + " & ".join(row_texts) + r" \\")
    if spec.has_floor:
        rows += [r"\midrule", *fit_floor_rows(spec, [("", [
            [r for (c, _, _), per in temp.items() if c == cohort
             for r in per.values()] for cohort, _, _ in COHORTS5])])]

    label = "tab:sec331-tailtemp"
    return longtable(
        rows, cohorts=COHORTS5, lead_cells=["Model", r"$T/c$"],
        short=spec.short("Tail-only temperature."),
        caption=spec.caption(label, r"Tail-only temperature with \code{mhattn}. "
                 r"Cells show medians across covariance choices; baseline "
                 r"$T=1$, other rows $T/c$. Checkpoints are re-scored, "
                 r"not retrained."
                 + (" Medians are taken within each seed, then averaged "
                    "over seeds." if tm.INTERVALS else "")),
        label=spec.label(label),
        font_size="scriptsize" if spec.b is None else "tiny", tabcolsep="1.4pt")


def table_temperature_grid(temp: dict, spec=BC) -> str:
    rows = []
    blocks = [
        (phase + " " + m.phrase, key, m.digits, m if phase == "Prior" else None)
        for m in spec.measures
        for phase, key in (("Prior", m.gen), ("Posterior", m.gt))
    ]
    for block_index, (title, key, digits, measure) in enumerate(blocks):
        if block_index:
            rows.append(r"\addlinespace[5pt]")
        rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\[1pt]")
        for fi, (family, label, _) in enumerate(FAMILIES):
            covs = sorted({k[2] for k in temp if k[1] == family},
                          key=lambda c: list(COV_LABEL).index(c))
            if fi:
                rows.append(r"\midrule")
            pairs = []
            for cov in covs:
                row_pairs = []
                for cohort, _, _ in COHORTS5:
                    v = temp.get((cohort, family, cov))
                    if v is None or "" not in v or "_T0.3_c0.001" not in v:
                        row_pairs.append(None)
                        continue
                    before, after = v[""], v["_T0.3_c0.001"]
                    row_pairs.append(None if before.get(key) is None
                                     or after.get(key) is None
                                     else (before, after))
                pairs.append(row_pairs)
            texts = [["---" for _ in COHORTS5] for _ in covs]
            for j in range(len(COHORTS5)):
                live = [i for i in range(len(covs)) if pairs[i][j] is not None]
                if not live:
                    continue
                best = min(pairs[i][j][1][key] for i in live)
                for i in live:
                    before, after = pairs[i][j]
                    endpoint = tm.value(after, key, digits)
                    if after[key] == best:
                        endpoint = tm.embolden(endpoint)
                    texts[i][j] = (
                        tm.value(before, key, digits) + r"$\to$" + endpoint
                    )
            rows.extend([
                f"{label} & {COV_LABEL[cov]} & " + " & ".join(tx) + r" \\"
                for cov, tx in zip(covs, texts)
            ])
        if measure is not None and measure.floor is not None:
            rows += [r"\midrule", floor_row(measure, [
                [r for (c, _, _), per in temp.items() if c == cohort
                 for r in per.values()] for cohort, _, _ in COHORTS5], n_lead=2)]
    table_label = "tab:sec331-tailtemp-grid"
    return longtable(
        rows, cohorts=COHORTS5, lead_cells=["Model", r"$\Sigma$"],
        short=spec.short("Tail-temperature grid."),
        caption=spec.caption(table_label, r"Tail temperature ($T=0.3$, $c=10^{-3}$) for every "
                 r"\code{mhattn} covariance cell. Blocks separate metrics "
                 r"and evaluation modes; cells stack baseline above "
                 r"$\to$ transformed values. Transformed minima are bold.",
                 layout="temperature_grid"),
        label=spec.label(table_label), font_size="tiny", tabcolsep="1.2pt")


def arm_table(data: dict, arms, *, key_pair, caption, short, label,
              cohorts=COHORTS3) -> str:
    rows = []
    for fi, (family, flabel, _) in enumerate(FAMILIES):
        if fi:
            rows.append(r"\midrule")
        labels, texts, vals = [], [], []
        for arm, alabel in arms:
            labels.append(f"{flabel} & {alabel}")
            tx, vl = [], []
            for cohort, _, _ in cohorts:
                row = data.get((cohort, family, arm))
                tx.append(key_pair(row))
                vl.append(None if row is None else row["gen_bray_curtis"])
            texts.append(tx)
            vals.append(vl)
        rows.extend(emit_block(labels, texts, vals))
    return longtable(rows, cohorts=cohorts, lead_cells=["Model", "Arm"],
                     caption=caption, short=short, label=label)


def table_hetero(het: dict, main: dict) -> str:
    rows = []
    for fi, (family, flabel) in enumerate((("ln", "LN"), ("ltn", "LTN"))):
        if fi:
            rows.append(r"\midrule")
        labels, texts, vals = [], [], []
        for cov in ("diag", "lowrank", "full"):
            labels.append(f"{flabel} & {COV_LABEL[cov]}")
            tx, vl = [], []
            for cohort, _, _ in COHORTS3:
                h = het.get((cohort, family, cov))
                m = main.get((cohort, family, cov))
                if h is None or m is None:
                    tx.append("---")
                    vl.append(None)
                    continue
                tx.append(f"{m['gen_bray_curtis']:.4f}"
                          rf"\,$\to$\,{h['gen_bray_curtis']:.4f}")
                vl.append(h["gen_bray_curtis"])
            texts.append(tx)
            vals.append(vl)
        rows.extend(emit_block(labels, texts, vals))
    return longtable(
        rows, cohorts=COHORTS3, lead_cells=["Model", r"$\Sigma$"],
        short="Heteroscedastic output covariance.",
        caption=(r"Heteroscedastic output covariance: prior-generative "
                 r"Bray--Curtis with $\Sigma$ constant $\to$ $\Sigma(\bm z)$ "
                 r"decoded per sample. Both arms are the same axis-A cell at "
                 r"the \code{mhattn} conditioner and differ only in this "
                 r"switch. Bold marks the best heteroscedastic value in each "
                 r"column and family; \code{hmc\_qc} full is not scored."),
        label="tab:sec331-hetero")


def main() -> None:
    temp = load_temperature()
    expected = sum(N_COV[f] for f, _, _ in FAMILIES) * len(COHORTS5)

    latent = load_arm_sweep("sec331_latent")
    het = load_arm_sweep("sec331_hetero", suffix="_het")

    # homoscedastic partners for the hetero table, from the main matrix
    main_cells: dict = {}
    for (cohort, family, cov), _ in list(het.items()):
        d = (OUTPUTS / FAMROOT[family] / cohort
             / f"{cohort}_{family}_{cov}_uzmhattn" / "metrics_paper.json")
        if d.exists():
            main_cells[(cohort, family, cov)] = _read(d, PROVENANCE_BASE)

    TEMP_OUT.write_text(
        "% Generated by experiments/render_extended_results.py.\n"
        f"% {len(temp)} mhattn cells x {len(TEMP_SETTINGS)} settings.\n"
        + table_temperature_summary(temp) + "\n")

    n_lat = len(FAMILIES) * len(COHORTS3) * 12
    parts = [
        "% Generated by experiments/render_extended_results.py.\n"
        f"% temperature {len(temp)} cells; latent {len(latent)}/{n_lat}; "
        f"hetero {len(het)}/18.\n",
        table_temperature_grid(temp),
        arm_table(latent, OBJECTIVE_ARMS, key_pair=pair,
                  short="Objective arms.",
                  caption=(r"Objective arms (\Cref{sec:loss}): "
                           r"prior-generative Bray--Curtis / richness RMSE "
                           r"(taxa). Every arm changes one factor away from "
                           r"the control, which is the promoted architecture "
                           r"retrained under this sweep's pins. Bold marks the "
                           r"lowest Bray--Curtis in each column and family; "
                           r"dashes are cells not scored."),
                  label="tab:sec331-objective-grid"),
        arm_table(latent, PRIOR_ARMS,
                  key_pair=lambda r: ("---" if r is None else
                                      f"{r['gen_bray_curtis']:.4f} / "
                                      f"{r['acc_u'] / r['chance']:.2f}"),
                  short="Prior arms.",
                  caption=(r"Fitted-prior arms (\Cref{sec:prior}): "
                           r"prior-generative Bray--Curtis / $\mathrm{Acc}_u$ "
                           r"as a multiple of chance. The probe is re-run on "
                           r"every arm because a mixture prior could encode "
                           r"study identity in its component assignments. Bold "
                           r"marks the lowest Bray--Curtis in each column and "
                           r"family; dashes are cells not scored."),
                  label="tab:sec331-prior-grid"),
        arm_table(latent, AMORT_ARMS, key_pair=pair,
                  short="Amortization arms.",
                  caption=(r"Random-effect amortization (\Cref{sec:amort}): "
                           r"prior-generative Bray--Curtis / richness RMSE "
                           r"(taxa), with and without the additive "
                           r"sample-level residual $\bm r_n$. Bold marks the "
                           r"lowest Bray--Curtis in each column and family; "
                           r"dashes are cells not scored."),
                  label="tab:sec331-amort-grid"),
        table_hetero(het, main_cells),
    ]
    APPX_OUT.write_text("\n".join(parts))
    print(f"wrote {TEMP_OUT.relative_to(ROOT)}")
    print(f"wrote {APPX_OUT.relative_to(ROOT)}")
    print(f"temperature {len(temp)}/{expected} cells, up to "
          f"{len(TEMP_SETTINGS)} settings each; "
          f"latent {len(latent)}/{n_lat}; hetero {len(het)}/18")


if __name__ == "__main__":
    main()

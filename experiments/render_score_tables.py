#!/usr/bin/env python
"""Render the sec-3.3.1 scores thesis.tex did not yet report, in its table style.

Every metrics_paper.json on disk also carries the equal-per-batch RDR squared
Hellinger distance for both draw types (``gt_``/``gen_hellinger2_equal_batch``),
the raw-data study probe ``acc_x`` with ``batch_retained_u/z``, and phenotype
probes on u and z. This prints LaTeX for them to stdout, split by a
``%%% APPENDIX`` marker, for pasting into thesis.tex.

Model selection is the thesis's own: per (cohort, likelihood), the architecture
cell with the lowest prior-generative Bray--Curtis. The follow-up and root-count
grids report every cell.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import table_metrics as tm
from table_metrics import COV_PAIRED as COV_SPEC, fit_floor_rows, num, with_cov
from table_style import style_rows

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FOLLOWUP_BC_OUT = ROOT / "thesis_assets" / "sec331_followup_bc.tex"
FOLLOWUP_COV_OUT = ROOT / "thesis_assets" / "sec331_followup_cov.tex"
H2_OUT = ROOT / "thesis_assets" / "sec331_h2_supplement.tex"
PROV = (0, 30, 500, 1.0)

C5 = [("combined4", "cMD--4", "cmd"), ("combined10", "cMD--10", "cmd"),
      ("disease_nonnewborn", "Disease", "cmd"),
      ("healthy_nonnewborn", "Healthy", "cmd"), ("hmc_qc", "HMC", "hmc")]
C3 = [C5[0], C5[3], C5[4]]
C4 = C5[:4]
FAM = [("dm", "DM", "sec331"), ("dtm", "DTM", "sec331"),
       ("ln", "LN", "sec331"), ("ltn", "LTN", "sec331"),
       ("pln", "PLN", "sec331_pln"), ("plntree", "PLN--Tree", "sec331_pln")]
COV = [("diag", "diagonal"), ("lowrank", "low-rank ($r=8$)"), ("full", "full"),
       ("glasso1", r"GL $\lambda=1$"), ("glasso10", r"GL $\lambda=10$"),
       ("glasso100", r"GL $\lambda=100$")]
UZ = [("linear", "linear"), ("film", "FiLM"), ("mlp", "MLP"),
      ("xattn1", "single cross-attn."), ("attention", "MrVI-style attention"),
      ("mhattn", "multi-head cross-attn.")]
DEPTH = [("Nfixed1k", "fixed 1k"), ("Nfixed10k", "fixed 10k"),
         ("Nfixed100k", "fixed 100k"), ("Nfixed1m", "fixed 1M"),
         ("Nreal", "observed"), ("Npoisrate", "batch Poisson"),
         ("Npoisroot", "latent Poisson--LN")]
LOSS = [("base", "control"), ("mrvi0p1", r"$\lambda_z=0.1$"),
        ("mrvi1", r"$\lambda_z=1$"), ("mrvi10", r"$\lambda_z=10$"),
        ("betaconst", r"constant $\beta$"), ("betasig", r"sigmoid $\beta$"),
        ("betacyc", r"cyclical $\beta$")]
PRIOR = [("base", "standard normal"), ("ugauss", "Gaussian prior"),
         ("umog10", "mixture ($K=10$)"), ("vamp", "VampPrior ($K=100$)")]
AMORT = [("base", "deterministic control"), ("amortmlp", "MLP-direct"),
         ("amortuz", r"$u\!\to\!z$ conditioner")]
PHENO = [("disease", "Disease"), ("age_category", "Age category"),
         ("gender", "Sex")]

MAIN_RE = re.compile(r"^(?P<f>plntree|pln|ltn|ln|dtm|dm)"
                     r"(?:_(?P<cov>diag|lowrank|full|glasso\d+))?_uz(?P<uz>[a-z0-9]+)$")


def _read(p: Path) -> dict:
    d = json.loads(p.read_text())
    got = (d["eval_seed"], d["m_draws"], d["cap_per_batch"], d["tail_temp"])
    if got != PROV:
        raise SystemExit(f"{p}: provenance {got} != {PROV}")
    return with_cov(d, p)


def load_main() -> dict:
    out = {}
    for c, _, _ in C5:
        for f, _, root in FAM:
            for p in (OUT / root / c).glob("*/metrics_paper.json"):
                m = MAIN_RE.fullmatch(p.parent.name[len(c) + 1:])
                if m and m["f"] == f:
                    out[(c, f, m["cov"], m["uz"])] = _read(p)
    return out


def load_arms(root: str) -> dict:
    """{(cohort, family, arm): row}; arm is the run name's last component."""
    out = {}
    for p in (OUT / root).glob("*/*/metrics_paper.json"):
        c = p.parent.parent.name
        stem = p.parent.name[len(c) + 1:]
        f = stem.split("_")[0]
        arm = stem.split("_")[-1] if root == "sec331_rootdepth" else stem.split("_", 1)[1]
        out[(c, f, arm)] = _read(p)
    return out


# ── shared scaffolding, copied from the hand-set thesis tables ───────────────

def _hdr_row(cohorts, lead: str) -> list[str]:
    n_cmd = sum(s == "cmd" for _, _, s in cohorts)
    has_hmc = any(s == "hmc" for _, _, s in cohorts)
    top = lead + " & " + " & ".join(l for _, l, _ in cohorts) + r" \\"
    blank = "&" * lead.count("&") + "& "
    if has_hmc:
        sub = (blank + rf"\multicolumn{{{n_cmd}}}{{>{{\columncolor{{cmdtint}}}}c"
               r"!{\color{gray!45}\vrule}}" "\n"
               r"{\footnotesize cMD --- shotgun, species}" "\n"
               r"& \multicolumn{1}{>{\columncolor{hmctint}}c}" "\n"
               r"{\footnotesize HMC --- 16S, genus} \\")
    else:
        sub = (blank + rf"\multicolumn{{{n_cmd}}}{{>{{\columncolor{{cmdtint}}}}c}}" "\n"
               r"{\footnotesize cMD --- shotgun, species} \\")
    return [top, sub]


def _colspec(cohorts, align: str, lead: str = "l") -> str:
    cells = []
    for i, (_, _, s) in enumerate(cohorts):
        if s == "hmc":
            cells.append(r"!{\color{gray!45}\vrule} >{\columncolor{hmctint}}" + align)
        else:
            cells.append(r">{\columncolor{cmdtint}}" + align)
    body = ""
    for i, c in enumerate(cells):
        body += (" " if i == 0 else ("\n" if i % 2 == 0 else " ")) + c
    return "@{}" + lead + body + "@{}"


def float_table(label, caption, cohorts, align, body, short=None) -> str:
    cap = rf"\caption[{short}]{{{caption}}}" if short else rf"\caption{{{caption}}}"
    return "\n".join([
        r"\begin{table}[!ht]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{4pt}", cap, rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{_colspec(cohorts, align)}}}", r"\toprule",
        *_hdr_row(cohorts, "Model"), r"\midrule", *body,
        r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def longtable(label, short, caption, cohorts, lead_cells, rows, align="c",
              colsep="3.2pt") -> str:
    ncol = len(lead_cells) + len(cohorts)
    n_cmd = sum(s == "cmd" for _, _, s in cohorts)
    spec = "@{}" + "l" * len(lead_cells) + " " + " ".join(
        (r"!{\color{gray!45}\vrule} >{\columncolor{hmctint}}" + align) if s == "hmc"
        else (r">{\columncolor{cmdtint}}" + align) for _, _, s in cohorts) + "@{}"
    head = [" & ".join(lead_cells) + " & " + " & ".join(l for _, l, _ in cohorts) + r" \\",
            " &" * (len(lead_cells) - 1) + rf" & \multicolumn{{{n_cmd}}}"
            r"{>{\columncolor{cmdtint}}c!{\color{gray!45}\vrule}}"
            r"{\footnotesize cMD --- shotgun, species} & \multicolumn{1}"
            r"{>{\columncolor{hmctint}}c}{\footnotesize HMC --- 16S, genus} \\"]
    return "\n".join([
        r"{\scriptsize", rf"\setlength{{\tabcolsep}}{{{colsep}}}",
        rf"\begin{{longtable}}{{{spec}}}",
        rf"\caption[{short}]{{{caption}}}\label{{{label}}}\\",
        r"\toprule", *head, r"\midrule", r"\endfirsthead",
        rf"\multicolumn{{{ncol}}}{{c}}{{\tablename\ \thetable\ continued}} \\",
        r"\toprule", *head, r"\midrule", r"\endhead",
        rf"\midrule \multicolumn{{{ncol}}}{{r}}{{\footnotesize continued}} \\",
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
        *rows, r"\end{longtable}", "}", ""])


def bold_down(texts: list[list[str]], vals: list[list]) -> None:
    """Bold the minimum of each column (cohorts are not comparable across)."""
    for j in range(len(vals[0])):
        live = [i for i in range(len(vals)) if vals[i][j] is not None]
        if live:
            b = min(live, key=lambda i: vals[i][j])
            texts[b][j] = rf"\best{{{texts[b][j]}}}"


def block_header(title: str, ncoh: int) -> str:
    return (rf"\multicolumn{{1}}{{@{{}}l}}{{\textit{{{title}}}}}"
            + " &" * ncoh + r" \\[-2pt]")


# ── main-text tables (selected architecture cells) ───────────────────────────

def selected(main: dict) -> dict:
    sel = {}
    for c, _, _ in C5:
        for f, _, _ in FAM:
            ks = [k for k in main if k[0] == c and k[1] == f]
            sel[(c, f)] = main[min(ks, key=lambda k: main[k]["gen_bray_curtis"])]
    return sel


def t_hellinger(sel: dict) -> str:
    body = []
    for bi, (key, title) in enumerate((("gt_hellinger2_equal_batch", "Posterior reconstruction"),
                                       ("gen_hellinger2_equal_batch", "Prior generation"))):
        if bi:
            body.append(r"\addlinespace[2pt]")
        body.append(block_header(title, len(C5)))
        vals = [[sel[(c, f)][key] for c, _, _ in C5] for f, _, _ in FAM]
        texts = [[f"{v:.4f}" for v in r] for r in vals]
        bold_down(texts, vals)
        body += [l + " & " + " & ".join(t) + r" \\" for (_, l, _), t in zip(FAM, texts)]
    return float_table(
        "tab:sec331-hellinger",
        r"Equal-per-study squared Hellinger distance \hsq{} for selected "
        r"models. Lower is better; $0.293$ denotes disjoint supports and "
        r"cohort minima are bold.",
        C5, "r", body, short="Squared Hellinger distance.")


def t_retained(sel: dict) -> str:
    body = []
    vals = [[sel[(c, f)]["batch_retained_u"] for c, _, _ in C5] for f, _, _ in FAM]
    texts = [[f"{nz(sel[(c, f)]['batch_retained_u'], 3)} / {nz(sel[(c, f)]['batch_retained_z'], 3)}"
              for c, _, _ in C5] for f, _, _ in FAM]
    bold_down(texts, vals)
    body += [l + " & " + " & ".join(t) + r" \\" for (_, l, _), t in zip(FAM, texts)]
    body.append(r"\midrule")
    accx = []
    for c, _, _ in C5:
        xs = sorted(sel[(c, f)]["acc_x"] for f, _, _ in FAM)
        accx.append(f"{xs[len(xs) // 2]:.3f}")
    body.append(r"\textit{raw data, $\mathrm{Acc}_x$} & " + " & ".join(accx) + r" \\")
    body.append(r"\textit{chance} & " + " & ".join(
        f"{sel[(c, 'dm')]['chance']:.3f}" for c, _, _ in C5) + r" \\")
    return float_table(
        "tab:sec331-batch-retained",
        r"Study signal retained relative to raw data: "
        r"$(\mathrm{Acc}_u-\mathrm{chance})/(\mathrm{Acc}_x-\mathrm{chance})$ / "
        r"the analogous $\bm z$ ratio. The lowest $\bm u$ ratio is bold.",
        C5, "c", body)


def t_phenotype(sel: dict) -> str:
    body = []
    for bi, (col, title) in enumerate(PHENO):
        if bi:
            body.append(r"\addlinespace[2pt]")
        body.append(block_header(title, len(C4)))
        for f, l, _ in FAM:
            cells = []
            for c, _, _ in C4:
                r = sel[(c, f)]
                u, z = r.get(f"phe_{col}_acc_u"), r.get(f"phe_{col}_acc_z")
                cells.append("---" if u is None else f"{u:.3f} / {z:.3f}")
            body.append(l + " & " + " & ".join(cells) + r" \\")
        ch = []
        for c, _, _ in C4:
            r = sel[(c, "dm")]
            v = r.get(f"phe_{col}_chance")
            ch.append("---" if v is None or r.get(f"phe_{col}_acc_u") is None
                      else f"{v:.3f}")
        body.append(r"\textit{chance} & " + " & ".join(ch) + r" \\")
    return float_table(
        "tab:sec331-phenotype",
        r"Cross-validated phenotype balanced accuracy, $\mathrm{Acc}_u / "
        r"\mathrm{Acc}_z$. Phenotypes are not model inputs; disease is constant "
        r"in Healthy, and HMC lacks phenotype metadata.",
        C4, "c", body, short="Phenotype prediction.")


# ── appendix grids ───────────────────────────────────────────────────────────

def nz(v: float, digits: int) -> str:
    """Drop the leading zero, as the cohort table's paired cells do."""
    t = f"{v:.{digits}f}"
    return t[1:] if t.startswith("0.") else t


def h2pair(r) -> str:
    return "---" if r is None else (f"{nz(r['gen_hellinger2_equal_batch'], 4)} / "
                                    f"{nz(r['gt_hellinger2_equal_batch'], 4)}")


def grid(label, short, caption, lead2, arms, lookup, cohorts, fams, fmt=h2pair,
         colsep="3.2pt", rank_key="gen_hellinger2_equal_batch",
         extra_rows=(), rank_key_post=None) -> str:
    rows = []
    for fi, (f, fl, _) in enumerate(fams):
        present = [(a, al) for a, al in arms if any(lookup(c, f, a) for c, _, _ in cohorts)]
        if not present:
            continue
        if rows:
            rows.append(r"\midrule")
        texts, vals = [], []
        post_vals = []
        for a, al in present:
            rs = [lookup(c, f, a) for c, _, _ in cohorts]
            texts.append([fmt(r) for r in rs])
            vals.append([None if r is None else r.get(rank_key) for r in rs])
            if rank_key_post is not None:
                post_vals.append([None if r is None else r.get(rank_key_post) for r in rs])
        if rank_key_post is None:
            bold_down(texts, vals)
        else:
            for j in range(len(cohorts)):
                for side, scores in enumerate((vals, post_vals)):
                    live = [i for i in range(len(present)) if scores[i][j] is not None]
                    if not live:
                        continue
                    best = min(scores[i][j] for i in live)
                    for i in live:
                        if scores[i][j] == best:
                            parts = texts[i][j].split(" / ")
                            parts[side] = rf"\best{{{parts[side]}}}"
                            texts[i][j] = " / ".join(parts)
        rows += [f"{fl} & {al} & " + " & ".join(t) + r" \\"
                 for (a, al), t in zip(present, texts)]
    if extra_rows:
        rows += [r"\midrule", *extra_rows]
    return longtable(label, short, caption, cohorts, ["Model", lead2], rows,
                     colsep=colsep)


def main() -> None:
    main_ = load_main()
    assert len(main_) == 265, len(main_)
    root = load_arms("sec331_rootdepth")
    assert len(root) == 140, len(root)
    lat = load_arms("sec331_latent")
    sel = selected(main_)

    h2_tables = [t_hellinger(sel)]
    print(h2_tables[-1])
    print(t_retained(sel))
    print(t_phenotype(sel))
    print("%%% APPENDIX")

    pair_txt = (r"Entries are prior / posterior \hsq{}; prior minima are bold "
                r"by family and cohort.")
    h2_tables.append(grid("tab:sec331-covariance-grid-h2", "Output-covariance grid, \\hsq{}.",
               r"Output-covariance grid with the multi-head cross-attention "
               r"batch map fixed. " + pair_txt,
               r"$\Sigma$", COV,
               lambda c, f, a: main_.get((c, f, a, "mhattn")), C5,
               [x for x in FAM if x[0] not in ("dm", "dtm")]))
    print(h2_tables[-1])
    h2_tables.append(grid("tab:sec331-conditioner-grid-h2", "Batch-map grid, \\hsq{}.",
               r"Batch-map grid. Gaussian families use rank-8 covariance. " + pair_txt,
               r"$g^{u\to z}$", UZ,
               lambda c, f, a: main_.get((c, f, None if f in ("dm", "dtm") else "lowrank", a)),
               C5, FAM, colsep="2.9pt"))
    print(h2_tables[-1])
    h2_tables.append(grid("tab:sec331-rootdepth-grid-h2", "Root-count grid, \\hsq{}.",
               r"Root-count grid. LN/LTN use GL $\lambda=1$; all models use "
               r"multi-head cross-attention. " + pair_txt,
               "Count depth", DEPTH, lambda c, f, a: root.get((c, f, a)), C5,
               FAM[:4]))
    print(h2_tables[-1])

    def trio(r) -> str:
        return "---" if r is None else (f"{nz(r['gen_hellinger2_equal_batch'], 4)} / "
                                        f"{nz(r['gt_hellinger2_equal_batch'], 4)} / "
                                        f"{nz(r['acc_u'], 3)}")
    trio_txt = (r"Entries are prior \hsq{} / posterior \hsq{} / "
                r"$\mathrm{Acc}_u$; prior minima are bold by family and cohort.")

    def bc_rich_pair(r) -> str:
        if r is None:
            return "---"
        return (r"\shortstack{prior "
                f"{nz(r['gen_bray_curtis'], 4)} / {r['gen_richness_rmse']:.2f}"
                r"\\posterior "
                f"{nz(r['gt_bray_curtis'], 4)} / {r['gt_richness_rmse']:.2f}" 
                r"}")

    bc_rich_txt = (r"Cells give prior and posterior Bray--Curtis / richness "
                   r"RMSE on separate lines; prior Bray--Curtis minima are "
                   r"bold. Conditioner and covariance follow each historical "
                   r"promoted reference.")
    bc_tables = []
    for lab, short, cap, arms in (
            ("tab:sec331-loss-grid-bc", "Loss-function grid, Bray--Curtis.",
             r"Loss-function variants (section~\ref{sec:loss}); the control is "
             r"the plain ELBO with linear warm-up. ", LOSS),
            ("tab:sec331-prior-grid-bc", "Fitted-prior grid, Bray--Curtis.",
             r"Fitted-prior variants (section~\ref{sec:prior}); dashes mark "
             r"models not fit. ", PRIOR),
            ("tab:sec331-amort-grid-bc", "Random-effect amortization grid, Bray--Curtis.",
             r"Random-effect amortization variants (section~\ref{sec:amort}). ",
             AMORT)):
        table = grid(lab, short, cap + bc_rich_txt, "Variant", arms,
                     lambda c, f, a: lat.get((c, f, a)), C3, FAM,
                     fmt=bc_rich_pair, rank_key="gen_bray_curtis")
        print(table)
        bc_tables.append(table)
    FOLLOWUP_BC_OUT.write_text(
        "% Generated by experiments/render_score_tables.py.\n"
        "% Complete Bray--Curtis and richness grids for the follow-up sweep.\n"
        + style_rows("\n\n".join(bc_tables)) + "\n")

    # Twins of the three grids above, in the same "prior a / b \\ posterior
    # a / b" cells: covariance distance where Bray--Curtis is, MMD^2 where
    # richness is (table_metrics.COV_PAIRED).
    cov_a, cov_b = COV_SPEC.a, COV_SPEC.b

    def cov_pair(r) -> str:
        if r is None or all(r.get(k) is None for k in COV_SPEC.keys):
            return "---"
        return (r"\shortstack{prior "
                f"{num(r.get(cov_a.gen), cov_a.digits)} / {num(r.get(cov_b.gen), cov_b.digits)}"
                r"\\posterior "
                f"{num(r.get(cov_a.gt), cov_a.digits)} / {num(r.get(cov_b.gt), cov_b.digits)}"
                r"}")

    tm.reset_shown()
    cov_tables = []
    for lab, short, cap, arms in (
            ("tab:sec331-loss-grid-bc", "Loss-function grid, Bray--Curtis.", "", LOSS),
            ("tab:sec331-prior-grid-bc", "Fitted-prior grid, Bray--Curtis.", "", PRIOR),
            ("tab:sec331-amort-grid-bc", "Random-effect amortization grid, Bray--Curtis.",
             "", AMORT)):
        floors = fit_floor_rows(COV_SPEC, [
            (al, [[lat.get((c, f, a)) for f, _, _ in FAM] for c, _, _ in C3])
            for a, al in arms])
        cov_tables.append(grid(
            COV_SPEC.label(lab).replace("-bc-cov", "-cov"),
            short.replace("Bray--Curtis.", "covariance."),
            COV_SPEC.caption(lab, ""), "Variant", arms,
            lambda c, f, a: lat.get((c, f, a)), C3, FAM,
            # whole-cell bold on the prior covariance minimum, exactly as the
            # original bolds its prior Bray--Curtis minimum
            fmt=cov_pair, rank_key=cov_a.gen,
            extra_rows=floors))
    if tm.shown():
        FOLLOWUP_COV_OUT.write_text(
            "% Generated by experiments/render_score_tables.py.\n"
            "% Covariance twins of sec331_followup_bc.tex.\n"
            + style_rows("\n\n".join(cov_tables)) + "\n")
    elif FOLLOWUP_COV_OUT.exists():
        FOLLOWUP_COV_OUT.unlink()      # never keep a twin from an earlier measure
        print(f"% removed stale {FOLLOWUP_COV_OUT.name}: no current covariance scores")
    else:
        print(f"% skip {FOLLOWUP_COV_OUT.name}: no covariance scores yet")

    for lab, short, cap, arms in (
            ("tab:sec331-loss-grid-h2", "Loss-function grid, \\hsq{}.",
             r"Loss-function variants (section~\ref{sec:loss}); the control is "
             r"the plain ELBO with linear warm-up. ", LOSS),
            ("tab:sec331-prior-grid-h2", "Fitted-prior grid, \\hsq{}.",
             r"Fitted-prior variants (section~\ref{sec:prior}); dashes mark "
             r"models not fit. ", PRIOR),
            ("tab:sec331-amort-grid-h2", "Random-effect amortization grid, \\hsq{}.",
             r"Random-effect amortization variants (section~\ref{sec:amort}). ",
             AMORT)):
        h2_tables.append(grid(lab, short, cap + trio_txt, "Variant", arms,
                              lambda c, f, a: lat.get((c, f, a)), C3, FAM,
                              fmt=trio))
        print(h2_tables[-1])

    H2_OUT.write_text(
        "% Generated by experiments/render_score_tables.py.\n"
        "% Supplementary RDR squared Hellinger tables.\n"
        + style_rows("\n\n".join(h2_tables)) + "\n")


if __name__ == "__main__":
    main()

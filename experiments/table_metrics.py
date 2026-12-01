"""What a Chapter-3 results table DISPLAYS, kept apart from what it SELECTS.

The current tables use ``ALL``: Bray--Curtis, richness RMSE, off-diagonal
covariance and MMD^2 in one table, under the original file name and label.

The older layout gave every Bray--Curtis / richness-RMSE table two twins: the same cells (the
same models, chosen by the same prior-Bray--Curtis rule), one displaying the
Frobenius distance between the OFF-DIAGONAL parts of the observed and generated
covariance matrices of the proportions (``COV``, experiments/evaluate_cov_frobenius.py),
the other the Gaussian-kernel MMD^2 (``MMD``, experiments/evaluate_mmd.py).
Only scores carrying the current ``COV_MEASURE`` / ``MMD_MEASURE`` are attached. Selection never
follows the displayed measure, so a twin is cell-for-cell comparable with its
original. ``BC`` reproduces the original tables byte for byte.

A twin also carries ``floor`` rows: the prior-generation distance of a perfect
generator at the same sample sizes. It is a property of the observed data, so it
is the same for every model on one bundle; where a table's arms are different
bundles (root count, rarefaction) it gets one floor row per arm.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

ROW_END = " " + chr(92) * 2

#: The provenance a covariance score must share with the metrics_paper row it
#: is attached to; anything else means the two were drawn under different
#: protocols and must not sit in one table.
SHARED_PROVENANCE = ("eval_seed", "m_draws", "cap_per_batch", "tail_temp",
                     "tail_cutoff")

#: The covariance measure the twins display. Must equal
#: evaluate_cov_frobenius.COV_MEASURE (pinned by tests/test_cov_frobenius.py);
#: a score file computed under any earlier definition -- the full-matrix
#: proportions/CLR distance before 2026-10-17 -- is ignored, never shown.
COV_MEASURE = "offdiag_frobenius_proportions"

#: The kernel two-sample measure (experiments/evaluate_mmd.py); same contract.
MMD_MEASURE = "rbf_mmd2_unbiased"


@dataclass(frozen=True)
class Measure:
    title: str              # block heading, e.g. "Bray--Curtis"
    phrase: str             # after "Prior"/"Posterior", e.g. "richness RMSE"
    gen: str                # prior-generation key
    gt: str                 # posterior-reconstruction key
    digits: int
    floor: str | None = None
    floor_label: str = r"\textit{floor}"


#: How a two-measure caption describes a fit cell, and its four-measure form.
_FIT_PHRASE = "Bray--Curtis prior / posterior above richness RMSE prior / posterior"
_FIT_ALL = (r"Bray--Curtis, richness RMSE, scaled CLR covariance error "
            r"$E_{\mathrm{cov}}$, and CLR-MMD$^2$, each prior / posterior")
_ALL_METRICS = (r"The four metrics are Bray--Curtis, richness RMSE (taxa), scaled CLR covariance error "
                r"$E_{\mathrm{cov}}$, and Gaussian-kernel CLR-MMD$^2$.")
_ALL_REF = (r"CLR covariance uses proportions clipped at $10^{-6}$; prior error is the debiased squared "
            r"off-diagonal distance divided by the estimated real covariance energy, normalized within each seed. "
            r"Posterior error is the corresponding plug-in reconstruction diagnostic. "
            r"$E_{\mathrm{train}}$ scores real training rows; lower is better and debiased estimates may be negative.")


@dataclass(frozen=True)
class Spec:
    tag: str                # "" = the original table
    a: Measure
    b: Measure | None
    rest: tuple[Measure, ...] = ()   # further measures: the combined table

    @property
    def measures(self) -> tuple[Measure, ...]:
        return (self.a,) + (() if self.b is None else (self.b,)) + self.rest

    @property
    def combined(self) -> bool:
        """More than two measures: every metric in one table."""
        return len(self.measures) > 2

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(key for m in self.measures for key in (m.gen, m.gt))

    @property
    def digits(self) -> tuple[int, ...]:
        return tuple(m.digits for m in self.measures for _ in range(2))

    @property
    def has_floor(self) -> bool:
        return any(m.floor is not None for m in self.measures)

    def label(self, label: str) -> str:
        return f"{label}-{self.tag}" if self.tag else label

    def short(self, short: str) -> str:
        if not self.tag:
            return short
        name = ("covariance and MMD$^2$" if self.b is not None else
                {"cov": "off-diagonal covariance", "mmd": "MMD$^2$"}[self.tag])
        return short.rstrip(".") + f", {name}."

    def caption(self, label: str, caption: str, *, layout: str = "paired") -> str:
        if self.combined:
            # A fit-cell caption names its two lines; widen that to four.
            # A block-layout caption gets the metric list appended instead.
            if _FIT_PHRASE in caption:
                text = (caption.replace(_FIT_PHRASE, _FIT_ALL)
                        .replace("all four minima", "all eight minima"))
            else:
                text = caption + " " + _ALL_METRICS
            return " ".join(filter(None, (text, _ALL_REF, interval_note())))
        if not self.tag:
            return caption
        if self.b is not None:
            return self._paired_caption(label, layout)
        if self.tag == "cov":
            kind = "Covariance"
            measure = (r"the Frobenius distance between the off-diagonal parts "
                       r"of the observed and generated covariance matrices of "
                       r"the proportions")
            note = (r"\textit{Floor} rows give the covariance distance of a "
                    r"perfect generator at the same sample sizes. The "
                    r"Gaussian-kernel MMD$^2$ counterpart is "
                    r"Table~\ref{" + MMD.label(label) + "}")
        else:
            kind = "Kernel two-sample"
            measure = (r"the unbiased Gaussian-kernel MMD$^2$ between CLR "
                       r"compositions")
            note = (r"There is no floor row: a model whose samples follow the "
                    r"observed distribution scores about 0, and this unbiased "
                    r"estimate can fall slightly below it")
        if layout == "temperature_grid":
            return (kind + r" counterpart of Table~\ref{" + label
                    + r"}: baseline $\to$ tail-temperature values, with "
                    r"Bray--Curtis and richness RMSE replaced by " + measure
                    + r" (section~\ref{sec:evaluation}). Prior generation and "
                    r"posterior reconstruction have separate blocks (equal "
                    r"study weights; lower is better); transformed minima are "
                    r"bold. " + note + ".")
        return (kind + r" counterpart of Table~\ref{" + label
                + r"}: the same model arms, with Bray--Curtis and richness "
                r"RMSE replaced by " + measure + r", prior / posterior "
                r"(section~\ref{sec:evaluation}; equal study weights; lower is "
                r"better; minima bold as there). " + note + ".")

    def _paired_caption(self, label: str, layout: str) -> str:
        # COV_PAIRED: covariance where Bray--Curtis is, MMD^2 where richness is.
        measures = (r"the Frobenius distance between the off-diagonal parts "
                    r"of the observed and generated covariance matrices of the "
                    r"proportions, and richness RMSE by the unbiased "
                    r"Gaussian-kernel MMD$^2$ between CLR compositions")
        floors = (r"\textit{Floor} rows give the covariance distance of a "
                  r"perfect generator at the same sample sizes; MMD$^2$ needs "
                  r"none, since a matching model scores about 0 and this "
                  r"unbiased estimate can fall slightly below it")
        if layout == "temperature_grid":
            return (r"Covariance and kernel counterpart of Table~\ref{" + label
                    + r"}: baseline $\to$ tail-temperature values, with "
                    r"Bray--Curtis replaced by " + measures + r" (section~"
                    r"\ref{sec:evaluation}). Each metric and evaluation mode has "
                    r"its own block (equal study weights; lower is better); "
                    r"transformed minima are bold. " + floors + ".")
        return (r"Covariance and kernel counterpart of Table~\ref{" + label
                + r"}: the same model arms and layout, with Bray--Curtis "
                r"replaced by " + measures + r" (section~\ref{sec:evaluation}; "
                r"equal study weights; lower is better; minima bold as there). "
                + floors + ".")

    def filename(self, name: str) -> str:
        return name.replace(".tex", f"_{self.tag}.tex") if self.tag else name


BC = Spec("",
          Measure("Bray--Curtis", "Bray--Curtis",
                  "gen_bray_curtis", "gt_bray_curtis", 4),
          Measure("Richness RMSE (taxa)", "richness RMSE",
                  "gen_richness_rmse", "gt_richness_rmse", 2))
#: The kernel measure is shown in CLR; evaluate_mmd.py also stores
#: gen/gt_mmd2_prop, so showing proportions is this one line (plus the word
#: "CLR" in the caption) and needs no rerun.
MMD_CLR = Measure("Gaussian-kernel MMD$^2$", "Gaussian-kernel MMD$^2$",
                  "gen_mmd2_clr", "gt_mmd2_clr", 4)
#: Every Bray--Curtis / richness table has two single-measure twins: the
#: off-diagonal covariance distance (main text, next to the original) and
#: MMD^2 (appendix). Until 2026-10-29 one twin carried both.
COV = Spec("cov",
           Measure("Scaled CLR covariance error",
                   "scaled CLR covariance error",
                   "gen_clr_rel_off", "gt_clr_rel_off", 4,
                   "gen_ref_train_clr_rel_off",floor_label=r"$E_{\mathrm{train}}$"),
           None)
MMD = Spec("mmd", MMD_CLR, None)
TWINS = (COV, MMD)
#: The older one-twin form (covariance + MMD^2 in one table), still used by the
#: in-sample follow-up grids (render_score_tables.py).
COV_PAIRED = Spec("cov", COV.a, MMD_CLR)
#: Every measure in one table (2026-11-01): Bray--Curtis, richness RMSE, the
#: off-diagonal covariance distance and MMD^2. It keeps the original table's
#: file name and label, and labels the covariance reference row F_ref, as
#: thesis.tex's evaluation section names it.
ALL = Spec("", BC.a, BC.b,
           (replace(COV.a, title=r"Scaled CLR covariance error $E_{\mathrm{cov}}$",
                    floor_label=r"$E_{\mathrm{train}}$"),
            MMD_CLR))

#: Count of displayed (non-missing) values since the last reset, so a renderer
#: can tell an empty twin -- no covariance scores synced yet -- from a real one.
_shown = 0
#: (source, run directory) pairs whose score was found but computed under an
#: earlier measure, and so was ignored.
_stale: set[tuple[str, str]] = set()


def stale() -> int:
    return len(_stale)


def reset_shown() -> None:
    global _shown
    _shown = 0


def shown() -> int:
    return _shown


def num(v, digits: int) -> str:
    global _shown
    if v is None:
        return "---"
    _shown += 1
    return f"{v:.{digits}f}"


#: Held-out cells carry ``<key>_sd`` (ddof=1 over seeds) and ``n_seeds``
#: (experiments/holdout_aggregate.py). With this on, ``value`` prints each
#: score with the half-width of a 95% t-interval over seeds.
INTERVALS = False
#: The seed counts behind the intervals shown since the last render.
seeds_seen: set[int] = set()


def t975(n: int) -> float:
    """t_{0.975, n-1}."""
    from scipy.stats import t
    return float(t.ppf(0.975, n - 1))


def concise(mean_text: str, hw: float, digits: int) -> str:
    """GUM concise notation: the half-width in units of the last digit shown,
    0.0433(69) = 0.0433 +/- 0.0069; one of 1 or more is written out,
    41.16(8.47). A five-cohort cell of "mean +/- half-width" pairs is too wide
    for a portrait page even in \\tiny; this form fits."""
    units = round(hw * 10 ** digits)
    if units < 10 ** digits:
        return f"{mean_text}({units})"
    return f"{mean_text}({hw:.{digits}f})"


def value(row: dict | None, key: str, digits: int) -> str:
    """One displayed score: ``num`` plus, under INTERVALS, its 95% interval."""
    v = None if row is None else row.get(key)
    text = num(v, digits)
    if INTERVALS and v is not None:
        sd, n = row.get(key + "_sd"), row.get("n_seeds")
        if sd is not None and n and n > 1:
            seeds_seen.add(int(n))
            text = concise(text, t975(int(n)) * sd / int(n) ** 0.5, digits)
    return text


def embolden(text: str) -> str:
    """Bold a displayed score's mean, leaving its interval plain."""
    head, sep, tail = text.partition("(")
    return rf"\best{{{head}}}" + sep + tail


def interval_note() -> str:
    """The caption sentence that explains the intervals ("" when off)."""
    if not INTERVALS:
        return ""
    return (r"Values are means over five held-out seeds with the half-width of "
            r"a 95\% $t$-interval over seeds, $t_{0.975,4}\,s/\sqrt5$, in "
            r"parentheses in units of the last digit: 0.0433(69) means "
            r"$0.0433\pm0.0069$, and 41.16(8.47) means $41.16\pm8.47$; bold "
            r"marks the lowest mean.")


ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Source:
    """One family of extra scores attached to a metrics_paper row."""
    stem: str                    # per-run file, e.g. metrics_cov[_T.._c..].json
    collect_dir: str             # DSI collect CSVs, relative to ROOT
    tag_key: str                 # the JSON field naming the measure
    tag: str                     # its current value
    prefixes: tuple[str, ...]    # keys copied onto the row


SOURCES = (
    Source("metrics_cov", "outputs/_cov_frobenius", "cov_measure", COV_MEASURE,
           ("gen_cov_", "gt_cov_")),
    Source("metrics_mmd", "outputs/_mmd", "mmd_measure", MMD_MEASURE,
           ("gen_mmd2_", "gt_mmd2_")),
)
_collected: dict[tuple[str, str], dict] = {}


def collected(source: Source, suffix: str) -> dict:
    """{run_dir: row} from DSI's collect file <stem>_all<suffix>.csv.

    The collect job flattens every run's JSON into one CSV, so a run whose own
    JSON did not come back in a per-root sync is still covered by the single
    collect-directory pull. Floats are written at full repr precision, so a
    value read here equals the JSON's exactly.
    """
    key = (source.stem, suffix)
    if key not in _collected:
        path = ROOT / source.collect_dir / f"{source.stem}_all{suffix}.csv"
        rows = {}
        if path.exists():
            with path.open(newline="") as stream:
                for r in csv.DictReader(stream):
                    rows[r["run_dir"]] = {
                        k: (float(v) if v and
                            (k in SHARED_PROVENANCE or k.startswith(source.prefixes))
                            else (None if v == "" else v))
                        for k, v in r.items()
                    }
        _collected[key] = rows
    return _collected[key]


def _run_dir(p: Path) -> str | None:
    # Lexical first: renderers build paths as ROOT/outputs/..., and resolve()
    # would carry them out of ROOT through any symlinked directory.
    for parent, root in ((p.parent, ROOT), (p.parent.resolve(), ROOT.resolve())):
        try:
            return str(parent.relative_to(root))
        except ValueError:
            continue
    return None


def with_scores(row: dict, paper_path) -> dict:
    """Attach every SOURCES score the run has, keyed by its prefixes.

    metrics_paper.json pairs with <stem>.json, and a tail-temperature score
    metrics_paper_T<t>_c<c>.json with <stem>_T<t>_c<c>.json. Only a score
    carrying the source's current tag counts; among those the run's own JSON
    wins and DSI's collect CSV is the fallback. A local JSON left from an
    earlier measure therefore never masks a current collect-CSV row.
    """
    p = Path(paper_path)
    suffix = p.stem[len("metrics_paper"):]
    run_dir = _run_dir(p)
    for source in SOURCES:
        own = p.with_name(p.name.replace("metrics_paper", source.stem, 1))
        candidates = []
        if own.exists():
            candidates.append((json.loads(own.read_text()), own))
        if run_dir is not None and run_dir in collected(source, suffix):
            candidates.append((collected(source, suffix)[run_dir],
                               ROOT / source.collect_dir
                               / f"{source.stem}_all{suffix}.csv"))
        current = [(e, f) for e, f in candidates if e.get(source.tag_key) == source.tag]
        if not current:
            if candidates:
                _stale.add((source.stem, str(p.parent)))
            continue
        extra, origin = current[0]
        for key in SHARED_PROVENANCE:
            if key in row and row.get(key) != extra.get(key):
                raise SystemExit(f"{origin}: {key}={extra.get(key)!r} for "
                                 f"{p.parent.name} but {p.name} has {row.get(key)!r}")
        row.update({k: v for k, v in extra.items() if k.startswith(source.prefixes)})
    from thesis_completion_data import attach_covd
    return attach_covd(row,p)


#: The name every renderer imports.
with_cov = with_scores


def floor_text(rows, measure: Measure) -> tuple[str, bool]:
    """(text, varies) for the floor shared by ``rows`` -- one bundle should
    give one value; a spread is printed as a range rather than hidden."""
    if measure.floor is None:
        return "", False
    vals = sorted({r[measure.floor] for r in rows
                   if r is not None and r.get(measure.floor) is not None})
    if not vals:
        return "---", False
    lo, hi = vals[0], vals[-1]
    if hi - lo <= 1e-9 * max(abs(hi), 1e-300):
        row = next(r for r in rows
                   if r is not None and r.get(measure.floor) == lo)
        return value(row, measure.floor, measure.digits), False
    return num(lo, measure.digits) + "--" + num(hi, measure.digits), True


def floor_row(measure: Measure, columns, n_lead: int) -> str:
    """One two-block-table floor row; ``columns`` = displayed rows per column."""
    cells = [floor_text(rows, measure)[0] for rows in columns]
    lead = [measure.floor_label] + [""] * (n_lead - 1)
    return " & ".join(lead + cells) + ROW_END


def fit_floor_rows(spec: Spec, arms, n_lead: int = 2) -> list[str]:
    """Floor rows for a fit-cell table.

    ``arms`` = [(arm_label, displayed rows per column)]. One row when every
    column's arms share a floor, else one row per arm. A combined table's
    floor row is one line holding only the measures that have a floor."""
    floored = [m for m in spec.measures if m.floor is not None]
    floor_label = floored[0].floor_label

    def cell(rows):
        if spec.combined:
            texts = [floor_text(rows, m) for m in floored]
            return " / ".join(t for t, _ in texts), any(v for _, v in texts)
        a, va = floor_text(rows, spec.a)
        if spec.b is None:
            return a, va
        if spec.b.floor is None:
            # the second measure has no floor (MMD^2): keep the cell two lines
            # tall so the floor sits level with the measure it belongs to
            return r"\shortstack{" + a + r"\\\strut}", va
        b, vb = floor_text(rows, spec.b)
        return r"\shortstack{" + a + r"\\" + b + "}", va or vb

    ncol = len(arms[0][1])
    union = [cell([r for _, cols in arms for r in cols[j]]) for j in range(ncol)]
    if not any(varies for _, varies in union):
        lead = [floor_label] + [""] * (n_lead - 1)
        return [" & ".join(lead + [t for t, _ in union]) + ROW_END]
    out = []
    for label, cols in arms:
        lead = [floor_label, label] + [""] * (n_lead - 2)
        out.append(" & ".join(lead + [cell(rows)[0] for rows in cols]) + ROW_END)
    return out

#!/usr/bin/env python
"""Rank the section-3.3.1 sweep on the three measures, and promote one cell per
(cohort, likelihood family) into the depth stage.

INPUT: the per-run ``metrics_paper.json`` files ``evaluate_paper_metrics.py``
writes (or the shard CSVs it leaves next to them).

RANKING CRITERION -- stated once, here, so the promotion is reproducible:

  primary   ``gen_bray_curtis`` -- measure 2, Generative Fidelity, the
            bias-corrected two-sample distance between the real batch and
            PRIOR draws. Lower is better. This is the measure that asks the
            generative question ("can it produce a cohort from scratch"),
            which is what section 3.3.1 is comparing likelihoods on.

  tie-break "if two are roughly equivalent, choose the simpler one" -- every
            cell within ``--tolerance`` (relative) of the best is treated as
            tied, and the SIMPLEST of those wins, by an explicit complexity
            order: covariance diag < lowrank < glasso < full, and conditioner
            linear < film < mlp < xattn1 < attention < mhattn (free parameter
            count, which is also the order they are listed in). The default
            tolerance is 0.10 -- deliberately generous, because this repo's own
            re-seeding experiments put a 2-5x spread on a single cohort's
            headline metric, so small gaps are not evidence.

  reported  measure 1 (gt_*) and measure 3 (acc_u / acc_z) are printed beside
            the ranking but do NOT enter it. Measure 3 in particular is a
            different question -- is u batch-corrected -- and a model can be
            good at one and bad at the other; collapsing them into a single
            score would hide exactly the trade-off section 3.3.1 wants to show.

    python experiments/sec331_scoreboard.py                     # full table
    python experiments/sec331_scoreboard.py --axis A            # one axis
    python experiments/sec331_scoreboard.py --promote           # write picks
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = ROOT / "outputs" / "sec331"

PRIMARY = "gen_bray_curtis"
# Aitchison and Shannon were dropped from the metric set on 2026-09-08; what
# is reported is one distance (BC energy statistic) plus richness RMSE.
REPORT_COLS = ["gen_bray_curtis", "gen_richness_rmse", "gt_bray_curtis",
               "gt_richness_rmse", "acc_u", "acc_z", "chance"]

#: simpler first. Ties inside --tolerance are broken by these.
COV_ORDER = ["diag", "lowrank", "glasso1", "glasso10", "glasso100", "full"]
UZ_ORDER = ["linear", "film", "mlp", "xattn1", "attention", "mhattn"]
#: ltn_pois/ln_pois are the Poisson-start ABLATION of LTN/LN (poisson_depth:
#: the composition model unchanged, a log-normal Poisson head added for the
#: total). They are listed as their own families so a promotion never mixes
#: them with the plain ltn/ln cells they exist to be compared against.
FAMILIES = ["ln", "ltn", "ln_pois", "ltn_pois", "pln", "plntree", "dm", "dtm"]

NAME_RE = re.compile(
    # LONGEST FIRST: "ltn_pois" has to win over "ltn", or the cell parses as an
    # ltn run whose covariance tag is "pois" and gets silently dropped.
    r"^(?P<cohort>.+?)_(?P<family>plntree|pln|ltn_pois|ln_pois|ltn|ln|dtm|dm)"
    r"(?:_(?P<cov>diag|lowrank|full|glasso[\d.]+))?"
    r"_uz(?P<uz>linear|film|mlp|xattn1|mhattn|attention)"
    r"(?P<extra>_.+)?$")


def parse_name(name: str) -> dict | None:
    m = NAME_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["extra"] = (d["extra"] or "").lstrip("_")
    d["cov"] = d["cov"] or "n/a"
    return d


def load(runs_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(runs_root.rglob("metrics_paper.json")):
        rec = json.loads(path.read_text())
        parsed = parse_name(rec.get("run_name", path.parent.name))
        if parsed is None:
            continue
        rec.update(parsed)
        rec["cohort"] = path.parent.parent.name
        rows.append(rec)
    if not rows:
        raise SystemExit(
            f"no metrics_paper.json under {runs_root}. Train and score first:\n"
            f"  ./experiments/sec331_submit.sh\n"
            f"  ./sync_from_dsi.sh --root {runs_root.name and 'outputs/' + runs_root.name} --slim")
    return pd.DataFrame(rows)


def rank_within(df: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """Add `rank`, `tied_with_best` and `simplicity` columns per group."""
    out = df.sort_values(PRIMARY).copy()
    best = float(out[PRIMARY].min())
    # Relative tolerance against the best, with an absolute floor so a best of
    # ~0 does not make the tolerance band vanishingly narrow.
    band = best + tolerance * abs(best) + 1e-6
    out["tied_with_best"] = out[PRIMARY] <= band
    out["simplicity"] = [
        (COV_ORDER.index(c) if c in COV_ORDER else len(COV_ORDER),
         UZ_ORDER.index(u) if u in UZ_ORDER else len(UZ_ORDER))
        for c, u in zip(out["cov"], out["uz"])]
    out["rank"] = range(1, len(out) + 1)
    return out


def pick(df: pd.DataFrame, tolerance: float):
    """The promoted cell: simplest among those tied with the best."""
    r = rank_within(df, tolerance)
    tied = r[r["tied_with_best"]]
    return tied.sort_values(["simplicity", PRIMARY]).iloc[0], r


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--tolerance", type=float, default=0.10,
                   help="relative band around the best that counts as tied "
                        "(default 0.10; see the module docstring)")
    p.add_argument("--axis", choices=("A", "B", "all"), default="all",
                   help="A = output covariance (uz pinned to the reference), "
                        "B = batch-effect decoder (covariance pinned)")
    p.add_argument("--promote", action="store_true",
                   help="write <runs-root>/_promoted.json for "
                        "gen_sec331_configs.py --stage depth --picks")
    args = p.parse_args()

    df = load(args.runs_root)
    print(f"{len(df)} scored runs under {args.runs_root}\n")

    if args.axis == "A":
        df = df[(df["uz"] == "mhattn") & (df["cov"] != "n/a")]
    elif args.axis == "B":
        df = df[df["cov"].isin(("lowrank", "n/a")) & (df["extra"] == "")]

    for cohort, g in df.groupby("cohort"):
        print(f"=== {cohort} " + "=" * (58 - len(cohort)))
        for fam in FAMILIES:
            gf = g[g["family"] == fam]
            if gf.empty:
                continue
            r = rank_within(gf, args.tolerance)
            print(f"  {fam.upper()}")
            for _, row in r.iterrows():
                mark = "*" if row["tied_with_best"] else " "
                print(f"   {mark} {row['cov']:<10s} uz={row['uz']:<10s}"
                      f"{('  ' + row['extra']) if row['extra'] else '':<10s}"
                      f" gen_BC={row[PRIMARY]:.4f}"
                      f"  gen_rRMSE={row['gen_richness_rmse']:.2f}"
                      f"  gt_BC={row['gt_bray_curtis']:.4f}"
                      f"  gt_rRMSE={row['gt_richness_rmse']:.2f}"
                      f"  acc_u={row['acc_u']:.3f}"
                      f"  acc_z={row['acc_z']:.3f}"
                      f"  chance={row['chance']:.3f}")
        print()

    if not args.promote:
        return
    picks = []
    for (cohort, fam), g in df.groupby(["cohort", "family"]):
        winner, _ = pick(g, args.tolerance)
        kw = {}
        if winner["cov"] != "n/a":
            if winner["cov"].startswith("glasso"):
                kw["psi_cov"] = "glasso"
                kw["glasso_lambda"] = float(winner["cov"][len("glasso"):])
            else:
                kw["psi_cov"] = winner["cov"]
        kw["uz"] = winner["uz"]
        if winner["extra"] == "fb025":
            kw["free_bits"] = 0.25
        picks.append({"cohort": cohort, "model_tag": fam,
                      "run_name": winner["run_name"],
                      PRIMARY: float(winner[PRIMARY]),
                      "cell_kwargs": kw})
        print(f"promote {cohort:20s} {fam:8s} -> {winner['run_name']}  "
              f"{PRIMARY}={float(winner[PRIMARY]):.4f}")
    out = args.runs_root / "_promoted.json"
    out.write_text(json.dumps(
        {"criterion": PRIMARY, "tolerance": args.tolerance, "picks": picks},
        indent=2) + "\n")
    print(f"\nwrote {out}\nnext:\n"
          f"  python experiments/gen_sec331_configs.py --stage depth --picks {out}")


if __name__ == "__main__":
    main()

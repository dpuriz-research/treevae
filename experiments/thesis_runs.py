#!/usr/bin/env python
"""Write the manifest of every trained run whose scores thesis.tex presents.

The list is not hand-maintained: it is whatever the three table renderers READ.
Each renderer funnels every score file it opens through one small reader
(``read_score`` / ``_read``); patching that reader to return the path instead
of the parsed JSON turns each renderer's own loaders into a run enumerator.
A run is in the manifest exactly when a thesis table draws a number from it,
so the manifest cannot drift from the tables as long as the tables are
re-rendered from the same tree.

Run it where the thesis tables are rendered (the laptop: its outputs/ mirror
holds every metrics_paper.json the tables were built from), then sync the TSV
to DSI, where the checkpoints are:

    $PY experiments/thesis_runs.py            # writes experiments/thesis_runs.tsv
    $PY experiments/thesis_runs.py --check    # print counts, write nothing

Tags say which table family a run feeds; one run can carry several (a main-
matrix mhattn cell is also a conditioner-grid cell). Current (100k) tables:
main, conditioner, hetero, rootdepth, raref, loss, amort, prior, and one
temp_T<t>_c<c> tag per tail-temperature setting that has a score. Historical
pre-100k appendix tables (render_score_tables.py + the hand-set
sec331_h2_extra.tex): hist_main, hist_rootdepth, hist_latent, hist_hetero.

NOT covered: the hand-entered "Historical temperature controls" tables
(tab:sec331-temperature-*-grid/-diagnostics/-h2). They come from the
2026-09-08 laptop investigation's node/leaf/residual transforms on cached
bundles, not from checkpoints under outputs/<root>/<cohort>/<run>.

Columns: run_dir (repo-relative), bundle (short hash of the run's config's
bundle_signature, used only to ORDER runs so a shard loads each bundle once),
config (repo-relative, or "?"), tags (comma-separated).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import render_current_ch3_tables as rc  # noqa: E402
import render_extended_results as rx  # noqa: E402
import render_score_tables as rs  # noqa: E402
from treevae.loader import bundle_signature  # noqa: E402

DEFAULT_OUT = ROOT / "experiments" / "thesis_runs.tsv"


def _paths_instead_of_scores() -> None:
    """Make every renderer's score reader return the path it was asked for."""
    rc.read_score = lambda path: path
    rx._read = lambda path, provenance: path
    rs._read = lambda path: path


def _add(runs: dict, score_path, tag: str) -> None:
    if score_path is None:
        return
    run_dir = Path(score_path).parent.relative_to(ROOT)
    runs[str(run_dir)].add(tag)


def current_tables(runs: dict) -> None:
    """Everything render_current_ch3_tables.py reads (and the temperature
    loader it imports from render_extended_results.py)."""
    for path in rc.load_main_matrix().values():
        _add(runs, path, "main")
    for path in rc.load_conditioner().values():
        _add(runs, path, "conditioner")
    for path in rc.load_rootdepth().values():
        _add(runs, path, "rootdepth")          # None = inapplicable PLN arm
    for path in rc.load_rarefaction().values():
        _add(runs, path, "raref")

    # The three follow-up tables build their lookups inline rather than
    # through a loader, so their loops are restated here verbatim.
    for cohort, _, _ in rc.FOLLOWUP_COHORTS:
        for family, _, _ in rc.FAMILIES:
            for tag, arms in (("loss", rc.LOSS_ARMS), ("amort", rc.AMORT_ARMS)):
                for arm, _ in arms:
                    _add(runs, rc.latent_score(cohort, f"{cohort}_{family}_{arm}"), tag)
            for root, arm, _, _ in rc.PRIOR_ARMS:
                name = f"{cohort}_{family}_{arm}"
                if root == "sec331_latent":
                    _add(runs, rc.latent_score(cohort, name), "prior")
                else:
                    p = ROOT / "outputs" / root / cohort / name / "metrics_paper.json"
                    _add(runs, p if p.exists() else None, "prior")
        for family in ("ln", "ltn"):
            for cov, _ in rc.COV_ARMS[family][:3]:
                p = (ROOT / "outputs" / "sec331_100k_hetero" / cohort
                     / f"{cohort}_{family}_{cov}_het" / "metrics_paper.json")
                _add(runs, p if p.exists() else None, "hetero")

    for per in rx.load_temperature().values():
        for suffix, path in per.items():
            if suffix:                          # "" is the T=1 main-matrix score
                _add(runs, path, "temp" + suffix)


def historical_tables(runs: dict) -> None:
    """The pre-100k appendix tables: render_score_tables.py's loaders, plus the
    hand-set sec331_h2_extra.tex (its Poisson block is a subset of
    sec331_rootdepth; its hetero block is sec331_hetero vs hist_main)."""
    for path in rs.load_main().values():
        _add(runs, path, "hist_main")
    for path in rs.load_arms("sec331_rootdepth").values():
        _add(runs, path, "hist_rootdepth")
    shown = {a for a, _ in rs.LOSS} | {a for a, _ in rs.PRIOR} | {a for a, _ in rs.AMORT}
    for (cohort, _, arm), path in rs.load_arms("sec331_latent").items():
        if arm in shown and cohort in {c for c, _, _ in rs.C3}:
            _add(runs, path, "hist_latent")
    for p in sorted((ROOT / "outputs" / "sec331_hetero").glob("*/*/metrics_paper.json")):
        _add(runs, p, "hist_hetero")


def config_index() -> dict[str, Path]:
    """out_dir -> config file over configs/treevae. Skips sync-client
    '<name> 2.json' copies, which carry superseded configs (see CLAUDE.md)."""
    index: dict[str, Path] = {}
    for p in sorted((ROOT / "configs" / "treevae").rglob("*.json")):
        if p.stem.endswith(" 2"):
            continue
        try:
            cfg = json.loads(p.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        out = cfg.get("out_dir") if isinstance(cfg, dict) else None
        if out:
            index.setdefault(str(Path(out)), p)
    return index


def bundle_key(config_path: Path | None) -> str:
    if config_path is None:
        return "?"
    sig = bundle_signature(json.loads(config_path.read_text()))
    return hashlib.sha1(sig.encode()).hexdigest()[:10]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--check", action="store_true", help="print counts only")
    args = ap.parse_args()

    _paths_instead_of_scores()
    runs: dict[str, set] = defaultdict(set)
    current_tables(runs)
    historical_tables(runs)

    index = config_index()
    rows, no_config = [], []
    for run_dir in sorted(runs):
        cfg = index.get(run_dir)
        if cfg is None:
            no_config.append(run_dir)
        rows.append((run_dir, bundle_key(cfg),
                     str(cfg.relative_to(ROOT)) if cfg else "?",
                     ",".join(sorted(runs[run_dir]))))

    per_tag = defaultdict(int)
    for tags in runs.values():
        for t in tags:
            per_tag[t] += 1
    for t in sorted(per_tag):
        print(f"  {t:<22} {per_tag[t]:>4}")
    baseline = sum(any(not t.startswith("temp_") for t in tags) for tags in runs.values())
    print(f"{len(rows)} run dirs ({baseline} scored at T=1), "
          f"{len({r[1] for r in rows})} distinct bundles")
    if no_config:
        print(f"WARNING: {len(no_config)} runs have no config with a matching "
              f"out_dir (bundle '?'; ordering only): {no_config[:5]}")
    if args.check:
        return
    out = Path(args.out)
    with out.open("w") as fh:
        fh.write("# Generated by experiments/thesis_runs.py -- every run a thesis "
                 "table draws a score from.\n")
        fh.write("run_dir\tbundle\tconfig\ttags\n")
        for row in rows:
            fh.write("\t".join(row) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

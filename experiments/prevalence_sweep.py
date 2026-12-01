#!/usr/bin/env python
"""Build and summarize the controlled taxa-prevalence fidelity sweep.

The sweep holds the four-study ``combined4`` cohort, covariates, split settings,
and training budgets fixed.  It changes only the global taxon detection-frequency
threshold used before pruning the phylogenetic tree.  Each cell is scored with
``score_one.py``'s equal-batch CLR MMD2 and RDR Hellinger2 estimators.

Examples:
  python experiments/prevalence_sweep.py write
  python experiments/prevalence_sweep.py summary

Training and scoring remain explicit commands so they can be scheduled on the
appropriate hardware without this helper silently starting a large job matrix.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs" / "treevae" / "prevalence_sweep"
OUTPUT_DIR = ROOT / "outputs" / "prevalence_sweep" / "combined4"

# These span the practical range from a sparse, broad tree through a very
# common-core tree.  0.15 is the repository's established baseline.
PREVALENCES = (0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)

# Keep each active family on its existing combined4 gold configuration.
MODELS = {
    "ltn": "combined4_ltn_elbo.json",
    "ln": "combined4_ln_elbo.json",
    "dmtree": "combined4_dtm_elbo.json",
}


def cell_name(prevalence: float, label: str) -> str:
    return f"prev_{prevalence:.3f}_{label}"


def write_configs() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    for prevalence in PREVALENCES:
        for label, base_name in MODELS.items():
            base_path = ROOT / "configs" / "treevae" / "gold" / base_name
            cfg = json.loads(base_path.read_text())
            name = cell_name(prevalence, label)
            cfg["min_prevalence"] = float(prevalence)
            cfg["out_dir"] = str(OUTPUT_DIR / name)
            cfg["_comment_prevalence_sweep"] = (
                "Controlled combined4 taxon-prevalence sweep: all base training "
                "settings are inherited from the corresponding gold config; only "
                "min_prevalence and out_dir differ. "
                f"family={label}; min_prevalence={prevalence:.3f}."
            )
            (CONFIG_DIR / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {len(PREVALENCES) * len(MODELS)} configs to {CONFIG_DIR}")


def summarize() -> int:
    rows = []
    for prevalence in PREVALENCES:
        for label in MODELS:
            run = OUTPUT_DIR / cell_name(prevalence, label)
            path = run / "metrics.json"
            if not path.exists():
                continue
            metrics = json.loads(path.read_text())
            rows.append({
                "prevalence": prevalence,
                "model": label,
                "K": metrics.get("K"),
                "h2": metrics.get("rdr_hellinger2_equal_batch"),
                "mmd2": metrics.get("mmd2_equal_batch"),
                "run": str(run.relative_to(ROOT)),
            })
    if not rows:
        print("No scored cells found. Run training, then score_one.py for each cell.")
        return 1

    df = pd.DataFrame(rows).sort_values(["prevalence", "h2", "mmd2"])
    out = OUTPUT_DIR / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("lower is better for both H2 and MMD2\n")
    for prevalence, group in df.groupby("prevalence", sort=True):
        print(f"prevalence >= {prevalence:.3f}  K={group['K'].dropna().iloc[0] if group['K'].notna().any() else '?'}")
        print(group[["model", "h2", "mmd2"]].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
        winner_h2 = group.loc[group["h2"].idxmin(), "model"] if group["h2"].notna().any() else "-"
        winner_mmd = group.loc[group["mmd2"].idxmin(), "model"] if group["mmd2"].notna().any() else "-"
        print(f"winner: H2={winner_h2}; MMD2={winner_mmd}\n")
    print(f"wrote {out}")
    return 0


def run_cell(prevalence: float, label: str) -> str:
    """Train then score one cell, skipping work already completed."""
    name = cell_name(prevalence, label)
    cfg = CONFIG_DIR / f"{name}.json"
    run = OUTPUT_DIR / name
    if (run / "metrics.json").exists():
        return f"skip {name} (already scored)"

    # Two workers with two BLAS/OpenMP threads each use this 8-core host without
    # the severe oversubscription caused by each PyTorch process taking all cores.
    env = os.environ | {
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
    }
    py = sys.executable
    subprocess.run([py, "experiments/train_treevae.py", "--config", str(cfg)],
                   cwd=ROOT, env=env, check=True)
    subprocess.run([py, "experiments/score_one.py", "--run", str(run),
                    "--rdr-epochs", "300"], cwd=ROOT, env=env, check=True)
    return f"done {name}"


def run_cells(prevalences: tuple[float, ...], jobs: int) -> int:
    missing = [p for p in prevalences if p not in PREVALENCES]
    if missing:
        raise ValueError(f"prevalences must be in {PREVALENCES}; got {missing}")
    write_configs()
    cells = [(p, label) for p in prevalences for label in MODELS]
    failures = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(run_cell, p, label): (p, label) for p, label in cells}
        for future in as_completed(futures):
            p, label = futures[future]
            try:
                print(future.result(), flush=True)
            except subprocess.CalledProcessError as exc:
                failures.append((p, label, exc.returncode))
                print(f"FAILED {cell_name(p, label)} (exit {exc.returncode})", flush=True)
    if failures:
        print(f"{len(failures)} cell(s) failed: {failures}")
        return 1
    return summarize()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("write", "run", "summary"))
    parser.add_argument("--prevalences", default="0.01,0.05,0.15,0.30,0.50",
                        help="comma-separated subset of the configured thresholds")
    parser.add_argument("--jobs", type=int, default=2,
                        help="concurrent train-and-score cells (default: 2)")
    args = parser.parse_args()
    if args.command == "write":
        write_configs()
        return 0
    if args.command == "run":
        prevalences = tuple(float(x) for x in args.prevalences.split(",") if x)
        if args.jobs < 1:
            parser.error("--jobs must be positive")
        return run_cells(prevalences, args.jobs)
    return summarize()


if __name__ == "__main__":
    sys.exit(main())

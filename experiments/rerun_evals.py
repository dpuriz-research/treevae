#!/usr/bin/env python
"""
rerun_evals.py — regenerate a run's evaluation plots into *timestamped* folders.

Each eval script is launched as a subprocess with
``--out-dir <run>/<eval_name>_<timestamp>`` so every rerun lands in its own
``<eval_description>_<timestamp>`` directory (history is preserved; the dashboard's
Evaluation-plots tab groups by eval name and defaults to the newest timestamp).
Every figure is already watermarked with a "generated: <ts>" caption by
``treevae.logging_utils.stamp_fig``.

Usage:
    # regenerate the eval plots that the default run currently has, wiping the
    # old (non-timestamped) folders first:
    python experiments/rerun_evals.py --run outputs/treevae/default --clean

    # only some evals, bigger Bray-Curtis cap:
    python experiments/rerun_evals.py --run outputs/treevae/default \
        --evals generation,sparsity,evaluation --cap 500

This script is what the dashboard "Run control → Evals" form launches.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"

# eval_name -> (script, flags-it-accepts).  --run / --out-dir are always passed.
#   "cap"         -> pass --cap
#   "top_batches" -> pass --top-batches
EVALS: dict[str, tuple[str, set[str]]] = {
    "generation":            ("generate_treevae.py",     {"top_batches"}),
    "evaluation":            ("evaluate_treevae.py",      {"top_batches", "cap"}),
    "sparsity":              ("sparsity_analysis.py",     {"top_batches", "cap"}),
    "disease_real_vs_gen":   ("disease_real_vs_gen.py",   {"cap"}),
    "disease_baseline_c2st": ("disease_baseline_c2st.py", {"cap"}),
    "ibd_eval":              ("ibd_eval.py",              {"cap"}),
    "latent_uz":             ("latent_uz_plot.py",        {"top_batches"}),
    "uz_penalty":            ("uz_penalty_plot.py",       set()),
}

# Evals the production `default` run currently produces (the rerun default set).
DEFAULT_EVALS = ["generation", "disease_real_vs_gen", "disease_baseline_c2st",
                 "ibd_eval", "latent_uz", "uz_penalty"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training run dir (has best_model.pt)")
    ap.add_argument("--evals", default=",".join(DEFAULT_EVALS),
                    help=f"comma list from {list(EVALS)}; default = {DEFAULT_EVALS}")
    ap.add_argument("--timestamp", default=None,
                    help="timestamp suffix (default: now, %%Y%%m%%d-%%H%%M%%S)")
    ap.add_argument("--cap", type=int, default=300, help="per-cell sample cap (O(n^2))")
    ap.add_argument("--top-batches", type=int, default=8, help="largest N batches to eval")
    ap.add_argument("--clean", action="store_true",
                    help="delete the run's old non-timestamped eval folders first")
    ap.add_argument("--python", default=sys.executable, help="python interpreter to use")
    ap.add_argument("--device", default=None, help="forwarded as --device when supported")
    args = ap.parse_args()

    run = (ROOT / args.run) if not Path(args.run).is_absolute() else Path(args.run)
    if not (run / "best_model.pt").exists():
        print(f"[rerun] ERROR: {run}/best_model.pt not found", flush=True)
        return 2

    requested = [e.strip() for e in args.evals.split(",") if e.strip()]
    unknown = [e for e in requested if e not in EVALS]
    if unknown:
        print(f"[rerun] ERROR: unknown evals {unknown}; choose from {list(EVALS)}",
              flush=True)
        return 2

    ts = args.timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"[rerun] run={run}  timestamp={ts}  evals={requested}", flush=True)

    if args.clean:
        for name in requested:
            old = run / name
            if old.is_dir():
                print(f"[rerun] removing old {old.relative_to(ROOT)}/", flush=True)
                shutil.rmtree(old)

    results: list[tuple[str, str, Path]] = []
    for name in requested:
        script, flags = EVALS[name]
        out_dir = run / f"{name}_{ts}"
        cmd = [args.python, str(EXP / script), "--run", str(run),
               "--out-dir", str(out_dir)]
        if "cap" in flags:
            cmd += ["--cap", str(args.cap)]
        if "top_batches" in flags:
            cmd += ["--top-batches", str(args.top_batches)]
        if args.device:
            cmd += ["--device", args.device]
        print(f"\n[rerun] === {name} -> {out_dir.relative_to(ROOT)}/ ===", flush=True)
        print(f"[rerun] $ {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        status = "ok" if rc == 0 else f"FAILED (rc={rc})"
        if rc != 0:
            print(f"[rerun] {name} {status} — continuing (covariate may be absent "
                  "for this run, e.g. disease/uz evals on an unconditional model)",
                  flush=True)
        results.append((name, status, out_dir))

    print("\n[rerun] ===== summary =====", flush=True)
    for name, status, out_dir in results:
        print(f"[rerun]   {name:24s} {status:18s} {out_dir.relative_to(ROOT)}/",
              flush=True)
    n_fail = sum(1 for _, s, _ in results if s != "ok")
    return 1 if n_fail == len(results) else 0


if __name__ == "__main__":
    raise SystemExit(main())

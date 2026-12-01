#!/usr/bin/env python
"""Resumable evaluator + aggregator for the cmd_age12plus_batchre_local_20260824
sweep (48 cells: {ltn,dtm,dm,ln} x {nogate,gate} x {linear,xattn1,mhattn} x
{mlp,uz} latent batch-random-effect conditioner, all matched cMD-taxa scale).

For each config in the sweep's MANIFEST.csv whose best_model.pt exists, runs
experiments/evaluate_treevae.py --all-batches --mode prior (same call the
"Pilot, Healthy 12+ CMD, 10 taxa" slide numbers were produced with, verified
against outputs/playground/healthy_age12plus_cmd_k10_amortized_batchre_{dtm,ltn}),
then folds the written alpha_by_batch.csv / beta_by_batch.csv into two summary
numbers per run:

  richness_abs_err = mean_b |gen_richness_b - real_richness_b|
  bray_gap         = mean_b (bc_real_gen_b - bc_real_real_b)

Skips any run whose evaluation/alpha_by_batch.csv is already newer than its
best_model.pt (resumable, same convention as the training runner). Writes one
row per config to <sweep_out_dir>/sweep_summary.csv, overwriting the file each
time so partial progress is always readable while the sweep is still training.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFGDIR = ROOT / "configs" / "treevae" / "cmd_age12plus_batchre_local_20260824"
MANIFEST = CFGDIR / "MANIFEST.csv"
PY = sys.executable


def read_manifest():
    with open(MANIFEST, newline="") as f:
        return list(csv.DictReader(f))


def run_eval(out_dir: Path, log_path: Path) -> bool:
    cmd = [PY, str(ROOT / "experiments" / "evaluate_treevae.py"),
           "--run", str(out_dir), "--all-batches", "--mode", "prior",
           "--cap", "300", "--device", "cpu"]
    env = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "VECLIB_MAXIMUM_THREADS": "2"}
    import os
    full_env = dict(os.environ, **env)
    with open(log_path, "w") as logf:
        r = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=full_env)
    return r.returncode == 0


def summarize(eval_dir: Path):
    import pandas as pd
    a = pd.read_csv(eval_dir / "alpha_by_batch.csv")
    b = pd.read_csv(eval_dir / "beta_by_batch.csv")
    richness_abs_err = (a.gen_richness - a.real_richness).abs().mean()
    bray_gap = (b.bc_real_gen - b.bc_real_real).mean()
    return float(richness_abs_err), float(bray_gap), int(len(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true",
                     help="loop until all 48 rows are evaluated, polling for new checkpoints")
    ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--max-minutes", type=int, default=180)
    args = ap.parse_args()

    rows = read_manifest()
    out_csv = ROOT / "outputs" / "local" / "cmd_age12plus_batchre_20260824" / "sweep_summary.csv"
    log_dir = ROOT / "logs" / "cmd_age12plus_batchre_local_20260824" / "eval"
    log_dir.mkdir(parents=True, exist_ok=True)

    start = time.time()
    while True:
        results = {}
        # load any prior results so we don't recompute on a resume
        if out_csv.exists():
            import pandas as pd
            prev = pd.read_csv(out_csv)
            results = {r["filename"]: r for _, r in prev.iterrows()}

        pending = 0
        for row in rows:
            fname = row["filename"]
            out_dir = ROOT / row["out_dir"]
            ckpt = out_dir / "best_model.pt"
            eval_dir = out_dir / "evaluation"
            alpha_csv = eval_dir / "alpha_by_batch.csv"

            if not ckpt.exists():
                pending += 1
                continue
            need_eval = (fname not in results) or \
                        (not alpha_csv.exists()) or \
                        (alpha_csv.stat().st_mtime < ckpt.stat().st_mtime)
            if need_eval:
                log_path = log_dir / f"{fname.replace('.json', '')}.log"
                print(f"[eval] {fname} ...", flush=True)
                ok = run_eval(out_dir, log_path)
                if not ok:
                    print(f"[eval] FAILED {fname} (see {log_path})", flush=True)
                    continue
            try:
                rerr, bgap, nb = summarize(eval_dir)
            except Exception as e:
                print(f"[eval] summarize failed for {fname}: {e}", flush=True)
                continue
            results[fname] = dict(
                filename=fname, family=row["family"], gate=row["gate"],
                uz_type=row["uz_type"],
                conditioner=row["latent_batch_re_conditioner"],
                n_batches=nb, richness_abs_err=rerr, bray_gap=bgap,
            )

        # write current results every pass
        if results:
            import pandas as pd
            df = pd.DataFrame(list(results.values()))
            cols = ["filename", "family", "gate", "uz_type", "conditioner",
                    "n_batches", "richness_abs_err", "bray_gap"]
            df = df[cols].sort_values(["family", "gate", "uz_type", "conditioner"])
            df.to_csv(out_csv, index=False)
            print(f"[eval] wrote {len(df)}/{len(rows)} rows to {out_csv}", flush=True)

        done = len(results)
        if done >= len(rows):
            print("[eval] all configs evaluated.", flush=True)
            break
        if not args.watch:
            break
        if (time.time() - start) / 60 > args.max_minutes:
            print("[eval] max-minutes exceeded, stopping watch.", flush=True)
            break
        print(f"[eval] {done}/{len(rows)} done, {pending} not yet trained; "
              f"sleeping {args.poll_seconds}s", flush=True)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Recompute the batch-weighting aggregates for every already-scored run.

The weighting spread is a pure function of metrics_per_batch.csv -- no model
reload, no generation, no bundle -- so adding a scheme (e.g. inv_n) does NOT
require re-scoring. This walks every metrics.json on disk, recomputes
aggregate_all_weightings() from the run's own per-batch CSV, and merges the
result back in, leaving every other key untouched.

    python experiments/backfill_weightings.py [--root outputs] [--dry-run]
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402
from treevae.eval_metrics import aggregate_all_weightings, BATCH_WEIGHTINGS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    schemes = list(BATCH_WEIGHTINGS)
    print(f"schemes: {schemes}")
    n_ok = n_skip = n_nochange = 0
    for mp in sorted((ROOT / args.root).rglob("metrics.json")):
        pb = mp.parent / "metrics_per_batch.csv"
        if not pb.exists():
            n_skip += 1
            continue
        try:
            df = pd.read_csv(pb)
            new = aggregate_all_weightings(df)
        except Exception as e:  # noqa: BLE001
            print(f"  SKIP {mp.parent.name}: {e}")
            n_skip += 1
            continue
        if not new:
            n_skip += 1
            continue
        m = json.loads(mp.read_text())
        if all(m.get(k) == v for k, v in new.items()):
            n_nochange += 1
            continue
        m.update(new)
        if not args.dry_run:
            mp.write_text(json.dumps(m, indent=2) + "\n")
        n_ok += 1
    verb = "would update" if args.dry_run else "updated"
    print(f"{verb} {n_ok}   already current {n_nochange}   skipped {n_skip}")


if __name__ == "__main__":
    main()

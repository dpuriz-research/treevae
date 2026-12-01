#!/usr/bin/env python
"""Average the held-out (test-set) scores of every replicate seed.

Reads experiments/holdout_runs.tsv (gen_holdout_configs.py) and, for each
source cell, the per-seed TEST scores its replicates wrote --
metrics_paper_test*.json, metrics_cov_test*.json, metrics_mmd_test*.json, one
file per tail-temperature setting. Every file must carry eval_split="test"
(the scorers stamp it) and, for covariance/MMD, the current measure tag;
anything else is an error rather than a silently mixed mean.

Writes, per source cell and tail setting:

    outputs/holdout/_mean/<root>/<cohort>/<name>/metrics_{paper,cov,mmd}[_T<t>_c<c>].json

the mean over seeds of every numeric score, with ``<key>_sd`` (ddof=1),
``n_seeds`` and ``seeds`` alongside, and the evaluation provenance copied
through. The tree mirrors outputs/, so the thesis renderers read it unchanged:
``render_current_ch3_tables.py --holdout`` points them at it. A cell gets a
mean only when ALL requested seeds are scored (--min-seeds lowers that for a
preview), and a mean left from an earlier pass is deleted when its cell falls
below the bar, so a table can never show a stale or partial average as if it
were complete. Also written:

    outputs/holdout/_aggregate/holdout_scores[_T..].csv    every seed, every key
    outputs/holdout/_aggregate/holdout_summary[_T..].csv   mean / sd / n per cell

    $PY experiments/holdout_aggregate.py
    $PY experiments/holdout_aggregate.py --min-seeds 1     # preview, partial cells
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import table_metrics as tm  # noqa: E402

STEMS = {"metrics_paper": None,
         "metrics_cov": ("cov_measure", tm.COV_MEASURE),
         "metrics_mmd": ("mmd_measure", tm.MMD_MEASURE)}
#: Copied through, and required to agree across seeds.
SHARED = ("eval_seed", "m_draws", "cap_per_batch", "gen_floor", "tail_temp",
          "tail_cutoff", "h2_fitted", "min_batch_n", "mmd_cap", "clr_eps",
          "cov_measure", "mmd_measure", "eval_split", "holdout_test_frac",
          "model", "loss_mode", "K", "n_batches", "n_batches_total",
          "n_batches_scored")
#: Per-replicate identity, dropped from the mean.
PER_SEED = ("run_name", "run_dir", "holdout_seed", "train_seed")
TAIL_RE = re.compile(r"^(?P<stem>metrics_(?:paper|cov|mmd))_test(?P<tail>(?:_T[^_]+_c[^_]+)?)\.json$")


def read_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)
    need = {"run_dir", "seed", "source_run_dir", "tags"}
    if not need <= set(df.columns):
        raise SystemExit(f"{path}: needs columns {sorted(need)}")
    df["seed"] = df["seed"].astype(int)
    return df


def numeric(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def combine(rows: list[dict], seeds: list[int], where: str) -> dict:
    """Mean over seeds of every numeric key; shared provenance copied."""
    out = {}
    for key in SHARED:
        vals = {json.dumps(r.get(key)) for r in rows}
        if len(vals) > 1:
            raise SystemExit(f"{where}: '{key}' differs across seeds: {sorted(vals)}")
        if key in rows[0]:
            out[key] = rows[0][key]
    keys = sorted({k for r in rows for k in r} - set(SHARED) - set(PER_SEED))
    for key in keys:
        vals = [r.get(key) for r in rows]
        if all(isinstance(v, bool) for v in vals):
            out[key] = float(np.mean(vals))          # share of seeds where true
        elif all(numeric(v) for v in vals):
            arr = np.asarray(vals, dtype=float)
            out[key] = float(arr.mean())
            if len(arr) > 1 and (key.startswith(("gen_", "gt_", "acc_", "batch_retained"))
                                 or "_acc_" in key):
                out[f"{key}_sd"] = float(arr.std(ddof=1))
        elif len({json.dumps(v) for v in vals}) == 1:
            out[key] = vals[0]
    out["n_seeds"] = len(rows)
    out["seeds"] = seeds
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="experiments/holdout_runs.tsv")
    ap.add_argument("--seeds", default="", help="default: every seed in the manifest")
    ap.add_argument("--min-seeds", type=int, default=0,
                    help="write a mean only with at least this many scored seeds "
                         "(default: all requested seeds)")
    ap.add_argument("--mean-root", default="outputs/holdout/_mean")
    ap.add_argument("--out-dir", default="outputs/holdout/_aggregate")
    args = ap.parse_args()

    df = read_manifest(ROOT / args.manifest)
    seeds = (sorted(int(s) for s in args.seeds.split(",")) if args.seeds
             else sorted(df["seed"].unique()))
    df = df[df["seed"].isin(seeds)]
    min_seeds = args.min_seeds or len(seeds)
    mean_root = ROOT / args.mean_root

    # {(stem, tail): {source: {seed: row}}}
    found: dict = defaultdict(lambda: defaultdict(dict))
    for r in df.itertuples():
        run = ROOT / r.run_dir
        if not run.is_dir():
            continue
        for f in run.glob("metrics_*_test*.json"):
            m = TAIL_RE.match(f.name)
            if m is None:
                continue
            row = json.loads(f.read_text())
            if row.get("eval_split") != "test":
                raise SystemExit(f"{f}: eval_split={row.get('eval_split')!r}, not a test score")
            if row.get("holdout_seed") != r.seed:
                raise SystemExit(f"{f}: holdout_seed {row.get('holdout_seed')} != manifest seed {r.seed}")
            tag = STEMS[m["stem"]]
            if tag is not None and row.get(tag[0]) != tag[1]:
                continue                       # an earlier measure: not current
            found[(m["stem"], m["tail"])][r.source_run_dir][r.seed] = row

    sources = df.drop_duplicates("source_run_dir").set_index("source_run_dir")["tags"]
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    written, removed = 0, 0
    coverage = defaultdict(lambda: [0, 0])               # (stem, tail) -> [complete, total]
    long_rows, summ_rows = defaultdict(list), defaultdict(list)
    for (stem, tail), per_source in sorted(found.items()):
        expected = (sources.index if tail == "" else
                    [s for s in sources.index
                     if f"temp{tail}" in sources[s].split(",")])
        for source in expected:
            got = per_source.get(source, {})
            coverage[(stem, tail)][1] += 1
            rel = Path(source).relative_to("outputs")
            path = mean_root / rel / f"{stem}{tail}.json"
            for seed, row in sorted(got.items()):
                long_rows[tail].append({"stem": stem, "source_run_dir": source,
                                        "tags": sources[source], "seed": seed,
                                        **{k: v for k, v in row.items() if numeric(v)}})
            if len(got) < min_seeds:
                if path.exists():
                    path.unlink(); removed += 1
                continue
            coverage[(stem, tail)][0] += 1
            use = sorted(got)
            mean = combine([got[s] for s in use], use, f"{source} {stem}{tail}")
            mean["source_run_dir"] = source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(mean, indent=2))
            written += 1
            for k, v in mean.items():
                if numeric(v) and not k.endswith("_sd") and f"{k}_sd" in mean:
                    summ_rows[tail].append({"stem": stem, "source_run_dir": source,
                                            "tags": sources[source], "metric": k,
                                            "mean": v, "sd": mean[f"{k}_sd"],
                                            "n_seeds": len(use),
                                            "se": mean[f"{k}_sd"] / math.sqrt(len(use))})
    for tail in sorted(set(long_rows) | set(summ_rows)):
        if long_rows[tail]:
            pd.DataFrame(long_rows[tail]).to_csv(out_dir / f"holdout_scores{tail}.csv", index=False)
        if summ_rows[tail]:
            pd.DataFrame(summ_rows[tail]).to_csv(out_dir / f"holdout_summary{tail}.csv", index=False)
    for (stem, tail), (done, total) in sorted(coverage.items()):
        print(f"  {stem + tail:<34} {done:>4}/{total} cells with >= {min_seeds} seeds")
    print(f"wrote {written} mean score files under {args.mean_root} "
          f"({removed} stale means removed); per-seed and summary CSVs in {args.out_dir}")


if __name__ == "__main__":
    main()

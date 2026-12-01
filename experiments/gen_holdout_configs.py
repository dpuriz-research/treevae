#!/usr/bin/env python
"""Held-out replicates of every run the CURRENT thesis tables draw on.

For each run in experiments/thesis_runs.tsv that carries a current-table tag
(main, conditioner, hetero, rootdepth, raref, loss, amort, prior -- the
historical pre-100k hist_* tables are not re-run), and for each seed, write a
copy of its config that differs in exactly three ways:

    "holdout":    {"test_frac": 0.3, "seed": s}   batch-stratified test split
    "train_seed": s                               init, val split, minibatches
    "out_dir":    outputs/holdout/s<s>/<root>/<cohort>/<name>

Everything else -- the model, the cohort, the data seed that drives count
resampling -- is the source config's, so the five replicates of a cell share
one bundle and differ only in which 30% is held out and in the training draw.
No out_dir can coincide with an existing run's: every one is under
--out-root, which the generator refuses to point at a source root.

Configs go to configs/treevae/holdout/{cmd,hmc}/s<s>__<root>__<name>.json --
one flat directory per loader, which is what gold.sbatch globs, sorted
seed-major so an array finishes a whole seed before starting the next. The
run manifest the scorers and the aggregator read is written next to
thesis_runs.tsv:

    experiments/holdout_runs.tsv   run_dir bundle config tags seed source_run_dir

    $PY experiments/gen_holdout_configs.py --check     # counts only
    $PY experiments/gen_holdout_configs.py             # write configs + manifest
    $PY experiments/gen_holdout_configs.py --tags main # one table family

Regenerating over an existing set is allowed only when it would write the
same files: a config directory with an array in flight must not be reindexed
(see gold.sbatch). --prune removes files the new set no longer contains.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_cov_frobenius as ecf  # noqa: E402

SOURCE_MANIFEST = "experiments/thesis_runs.tsv"
OUT_MANIFEST = "experiments/holdout_runs.tsv"
CFG_ROOT = "configs/treevae/holdout"
OUT_ROOT = "outputs/holdout"
#: Tags whose runs are trained. temp_* tags ride along on the main-matrix runs
#: (they are scored at a tail temperature, not trained separately).
TRAIN_TAGS = ("main", "conditioner", "hetero", "rootdepth", "raref", "loss",
              "amort", "prior")


def holdout_config(src: dict, seed: int, test_frac: float, out_dir: str,
                   source: dict) -> dict:
    cfg = dict(src)
    cfg["holdout"] = {"test_frac": test_frac, "seed": seed}
    cfg["train_seed"] = seed
    cfg["out_dir"] = out_dir
    cfg["_holdout_source"] = source
    cfg["_comment"] = (f"HELD-OUT replicate s{seed} (test_frac={test_frac}) of "
                       f"{source['config']} -- see experiments/gen_holdout_configs.py. "
                       + src.get("_comment", ""))
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=SOURCE_MANIFEST)
    ap.add_argument("--tags", default=",".join(TRAIN_TAGS),
                    help="train runs carrying ANY of these tags")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--cfg-root", default=CFG_ROOT)
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--manifest-out", default=OUT_MANIFEST)
    ap.add_argument("--check", action="store_true", help="print counts, write nothing")
    ap.add_argument("--prune", action="store_true",
                    help="delete configs under --cfg-root the new set does not contain")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    want = {t.strip() for t in args.tags.split(",") if t.strip()}
    unknown = want - set(TRAIN_TAGS)
    if unknown:
        raise SystemExit(f"--tags: {sorted(unknown)} are not trained tags {TRAIN_TAGS}")
    src = ecf.read_manifest(ROOT / args.source)
    src = src[src["tag_set"].apply(lambda s: bool(s & want))]
    out_root = args.out_root.rstrip("/")
    if any(r.startswith(out_root + "/") or r == out_root for r in src["run_dir"]):
        raise SystemExit(f"--out-root {out_root} contains a source run")

    files: dict[Path, dict] = {}
    manifest = []
    for row in src.sort_values("run_dir").itertuples():
        if row.config == "?":
            raise SystemExit(f"{row.run_dir}: no source config")
        cfg_src = json.loads((ROOT / row.config).read_text())
        if cfg_src.get("holdout"):
            raise SystemExit(f"{row.config} already carries a holdout split")
        if cfg_src.get("model") == "mbgan":
            raise SystemExit(f"{row.config}: MB-GAN has no held-out scorer")
        parts = Path(row.run_dir).parts            # outputs/<root>/<cohort>/<name>
        if len(parts) != 4 or parts[0] != "outputs":
            raise SystemExit(f"{row.run_dir}: expected outputs/<root>/<cohort>/<name>")
        _, root, cohort, name = parts
        loader = cfg_src.get("loader", "cmd")
        # keep the temperature tags (scoring-only arms on the same runs);
        # drop the historical ones, which no current table reads
        tags = sorted(t for t in row.tag_set if not t.startswith("hist_"))
        source = {"config": row.config, "run_dir": row.run_dir, "tags": tags}
        for seed in seeds:
            out_dir = f"{out_root}/s{seed}/{root}/{cohort}/{name}"
            path = ROOT / args.cfg_root / loader / f"s{seed}__{root}__{name}.json"
            files[path] = holdout_config(cfg_src, seed, args.test_frac, out_dir, source)
            manifest.append((out_dir, row.bundle, str(path.relative_to(ROOT)),
                             ",".join(tags), str(seed), row.run_dir))

    dup = [p for p, c in Counter(m[0] for m in manifest).items() if c > 1]
    if dup:
        raise SystemExit(f"duplicate out_dirs: {dup[:5]}")
    per_loader = Counter(p.parent.name for p in files)
    per_tag = Counter(t for m in manifest for t in m[3].split(",") if m[4] == str(seeds[0]))
    print(f"{len(src)} source runs x {len(seeds)} seeds = {len(files)} configs "
          f"({dict(per_loader)}); test_frac={args.test_frac}")
    for t in sorted(per_tag):
        print(f"  {t:<20} {per_tag[t]:>4} runs per seed")
    if args.check:
        return

    # refuse to reindex a directory unless the new set writes the same files
    existing = {p for d in {p.parent for p in files} for p in d.glob("*.json")}
    sync_dups = sorted(p for d in {p.parent for p in files} for p in d.glob("* 2.json"))
    if sync_dups:
        raise SystemExit(f"sync-client duplicates present, e.g. {sync_dups[0]}: "
                         f"find {args.cfg_root} -name '* 2.json' -delete")
    extra = existing - set(files)
    if extra and not args.prune:
        raise SystemExit(f"{len(extra)} configs under {args.cfg_root} are not in the "
                         f"new set (e.g. {sorted(extra)[0].name}); rerun with --prune "
                         "if no array is running over that directory")
    changed = 0
    for path, cfg in files.items():
        text = json.dumps(cfg, indent=2) + "\n"
        if path.exists() and path.read_text() == text:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        changed += 1
    for p in extra:
        p.unlink()
    out = ROOT / args.manifest_out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write("# Generated by experiments/gen_holdout_configs.py -- held-out "
                 "replicates of every current-table run.\n")
        fh.write("run_dir\tbundle\tconfig\ttags\tseed\tsource_run_dir\n")
        for m in manifest:
            fh.write("\t".join(m) + "\n")
    print(f"wrote {changed} configs ({len(files) - changed} unchanged, {len(extra)} "
          f"pruned) under {args.cfg_root}; manifest {args.manifest_out}")


if __name__ == "__main__":
    main()

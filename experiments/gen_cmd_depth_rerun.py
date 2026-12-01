#!/usr/bin/env python
"""Every current-table cMD run, re-run under four root-count (sequencing depth)
arms, held out exactly as the thesis tables are.

The 404 cMD runs the current tables draw on (main, conditioner, hetero, loss,
prior, amort -- the rootdepth/raref grids ARE depth experiments and are not
re-run) all resample every row to a fixed 100,000 reads. Each arm replaces
that with the row's own depth and differs only in what N is and how a NEW
sample's N is drawn:

    nreads       count_depth="n_reads": each row's real number_reads.
                 Generation bootstraps N from the target study's real depths.
    nreads1k     number_reads / 1000 with a SMOOTH FLOOR (below), same
                 bootstrap. The divisor keeps resampling noise realistic.
    pois_global  nreads1k's data; generated N ~ Poisson(lambda), ONE rate
                 for every study, estimated from the objective
                 (depth_gen="poisson_global").
    pois_batch   nreads1k's data; N ~ Poisson(lambda_s), one rate per study
                 (depth_gen="poisson").

The two Poisson arms change only how a new sample's N is drawn -- the
composition likelihood conditions on the observed N in every arm -- so they
read against nreads1k. PLN and PLN-Tree model N themselves; for them the
Poisson arms replace the root draw at generation with the same law
(pln.PLN_DEPTH_LAWS), so all four arms apply to all six families.

THE SMOOTH FLOOR. A plain /1000 sends the shallowest cMD rows to a few hundred
counts: 323,321 reads -> 323. A row's depth sets which proportions survive the
multinomial draw, and measured on these four cohorts (expected detected taxa
over observed richness, sum_k 1-(1-p_k)^N):

    depth N        1,000   10,000   median /1000 (29-43k)
    taxa kept      63-68%  88-90%   96%

so those rows lose a third to a half of their taxa. tree.rarefy_depth's soft
floor maps a row with R reads to

    N' = min(R, ((R/1000)^4 + m^4)^(1/4)),   m = 10,000

-- unchanged (to 0.1%) wherever R/1000 >= 4m, lifted smoothly to ~m below it,
strictly increasing in R, never above R. m = 10,000 is where the median row
keeps ~90% of its taxa. Measured per cohort: rows under 10k (0.3-4.0%) are
lifted by >=19%, 3-8% of rows move by >5%, 16-33% by >1% (mostly the
10-22k band), and the median row by 0.07-0.34%. --soft-floor / --soft-power
change it (a larger power sharpens the bend).

Configs: configs/treevae/depth_rerun/cmd/s<seed>__<arm>__<root>__<name>.json
(one flat directory, seed-major). Runs: outputs/depth_rerun/<arm>/s<seed>/
<root>/<cohort>/<name>. Manifest (scorers + aggregator):
experiments/depth_rerun_runs.tsv, whose source_run_dir is a per-ARM key
(outputs/depth_rerun/<arm>/<root>/<cohort>/<name>) so the four arms of one
source run aggregate to four separate means.

    $PY experiments/gen_cmd_depth_rerun.py --check              # counts only
    $PY experiments/gen_cmd_depth_rerun.py                      # write all
    $PY experiments/gen_cmd_depth_rerun.py --seeds 0 --arms nreads,nreads1k
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_cov_frobenius as ecf  # noqa: E402
from treevae.loader import bundle_signature  # noqa: E402

SOURCE_MANIFEST = "experiments/thesis_runs.tsv"
OUT_MANIFEST = "experiments/depth_rerun_runs.tsv"
CFG_ROOT = "configs/treevae/depth_rerun"
OUT_ROOT = "outputs/depth_rerun"
TRAIN_TAGS = ("main", "conditioner", "hetero", "loss", "prior", "amort")
ARMS_ALL = ("nreads", "nreads1k", "pois_global", "pois_batch")


def arm_overrides(arm: str, soft_floor: float, soft_power: float) -> dict:
    real = {"count_depth": "n_reads", "poisson_depth": False}
    scaled = {**real, "rarefy_frac": 0.001, "min_rarefied_depth": 1,
              "rarefy_soft_floor": soft_floor, "rarefy_soft_power": soft_power}
    return {
        "nreads":      {**real, "rarefy_frac": 1.0, "depth_gen": "empirical"},
        "nreads1k":    {**scaled, "depth_gen": "empirical"},
        "pois_global": {**scaled, "depth_gen": "poisson_global"},
        "pois_batch":  {**scaled, "depth_gen": "poisson"},
    }[arm]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default=",".join(ARMS_ALL))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tags", default=",".join(TRAIN_TAGS),
                    help="re-run cMD runs carrying ANY of these tags")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--soft-floor", type=float, default=10_000.0)
    ap.add_argument("--soft-power", type=float, default=4.0)
    ap.add_argument("--check", action="store_true", help="print counts, write nothing")
    ap.add_argument("--prune", action="store_true",
                    help="delete configs under the config dir the new set does not contain")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = set(arms) - set(ARMS_ALL)
    if bad:
        raise SystemExit(f"--arms: unknown {sorted(bad)}; choose from {ARMS_ALL}")
    seeds = [int(s) for s in args.seeds.split(",")]
    want = {t.strip() for t in args.tags.split(",") if t.strip()}
    if want - set(TRAIN_TAGS):
        raise SystemExit(f"--tags: {sorted(want - set(TRAIN_TAGS))} not in {TRAIN_TAGS}")

    src = ecf.read_manifest(ROOT / SOURCE_MANIFEST)
    src = src[src["tag_set"].apply(lambda s: bool(s & want))]
    files: dict[Path, dict] = {}
    manifest = []
    n_src = 0
    for row in src.sort_values("run_dir").itertuples():
        if row.config == "?":
            raise SystemExit(f"{row.run_dir}: no source config")
        cfg_src = json.loads((ROOT / row.config).read_text())
        if cfg_src.get("loader", "cmd") != "cmd":
            continue
        if cfg_src.get("holdout") or cfg_src.get("model") == "mbgan":
            raise SystemExit(f"{row.config}: unexpected holdout/MB-GAN source")
        _, root, cohort, name = Path(row.run_dir).parts   # outputs/<root>/<cohort>/<name>
        n_src += 1
        tags = sorted(t for t in row.tag_set if not t.startswith("hist_"))
        for seed in seeds:
            for arm in arms:
                cfg = dict(cfg_src)
                cfg.update(arm_overrides(arm, args.soft_floor, args.soft_power))
                cfg["holdout"] = {"test_frac": args.test_frac, "seed": seed}
                cfg["train_seed"] = seed
                out_dir = f"{OUT_ROOT}/{arm}/s{seed}/{root}/{cohort}/{name}"
                cfg["out_dir"] = out_dir
                cfg["_depth_rerun"] = {"arm": arm, "source_config": row.config,
                                       "source_run_dir": row.run_dir}
                cfg["_comment"] = (f"DEPTH RE-RUN arm={arm}, held-out s{seed} of "
                                   f"{row.config} -- see experiments/gen_cmd_depth_rerun.py")
                path = ROOT / CFG_ROOT / "cmd" / f"s{seed}__{arm}__{root}__{name}.json"
                files[path] = cfg
                bundle = hashlib.sha1(bundle_signature(cfg).encode()).hexdigest()[:10]
                key = f"{OUT_ROOT}/{arm}/{root}/{cohort}/{name}"
                manifest.append((out_dir, bundle, str(path.relative_to(ROOT)),
                                 ",".join(tags + [f"depth_{arm}"]), str(seed), key, arm))

    dup = [p for p, c in Counter(m[0] for m in manifest).items() if c > 1]
    if dup:
        raise SystemExit(f"duplicate out_dirs: {dup[:5]}")
    print(f"{n_src} source cMD runs x {len(arms)} arms x {len(seeds)} seeds "
          f"= {len(files)} configs; arms {arms}; soft floor {args.soft_floor:g} "
          f"(k={args.soft_power:g}); {len({m[1] for m in manifest})} distinct bundles")
    if args.check:
        return

    cfg_dir = ROOT / CFG_ROOT / "cmd"
    sync_dups = sorted(cfg_dir.glob("* 2.json")) if cfg_dir.is_dir() else []
    if sync_dups:
        raise SystemExit(f"sync-client duplicates present, e.g. {sync_dups[0]}: "
                         f"find {CFG_ROOT} -name '* 2.json' -delete")
    existing = set(cfg_dir.glob("*.json")) if cfg_dir.is_dir() else set()
    extra = existing - set(files)
    if extra and not args.prune:
        raise SystemExit(f"{len(extra)} configs under {CFG_ROOT}/cmd are not in the new "
                         f"set (e.g. {sorted(extra)[0].name}); rerun with --prune if no "
                         "array is running over that directory")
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
    with (ROOT / OUT_MANIFEST).open("w") as fh:
        fh.write("# Generated by experiments/gen_cmd_depth_rerun.py -- cMD root-count "
                 "re-run, held out.\n")
        fh.write("run_dir\tbundle\tconfig\ttags\tseed\tsource_run_dir\tarm\n")
        for m in manifest:
            fh.write("\t".join(m) + "\n")
    print(f"wrote {changed} configs ({len(files) - changed} unchanged, {len(extra)} "
          f"pruned) under {CFG_ROOT}/cmd; manifest {OUT_MANIFEST}")


if __name__ == "__main__":
    main()

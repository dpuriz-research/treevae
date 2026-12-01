#!/usr/bin/env python
"""cMD high fixed-depth sweep: Table 4's root-count cells at N = 1M, 10M, 50M,
100M, held out 70/30 by study, seeds 0-4, scored with and without a hard
detection threshold on the GENERATED samples.

Cells: the six families at Table 4's pinned settings (all mhattn; DM/DTM
conjugate; LN/LTN glasso lambda=1; PLN/PLN-Tree rank-8), on the four cMD
cohorts, taken from the Table 4 fixed-1M configs with only count_depth,
holdout, train_seed and out_dir changed:
    configs/treevae/sec331_100k_rootdepth/cmd/<cohort>_<fam>_Nfixed1m.json
    configs/treevae/sec331_100k_rootdepth_pln/cmd/<cohort>_<fam>_Nfixed1m.json

The training data are the usual fixed-depth multinomial draws at N; nothing is
thresholded there. The threshold is a GENERATION-time transform, so it needs
no retraining: a taxon with p < t/N is set to 0 and the composition renormalised
before counts are drawn. N here is the NOMINAL TRAINING depth. For LN/LTN/
DM/DTM it is also the generated depth, making this an expected-read threshold.
PLN/PLN-Tree draw their own totals, so for them it is a probability cutoff
indexed by nominal depth, not a per-sample expected-read threshold.
That is tail_temp's T = 0 limit with cutoff c = t/N (treevae.tail_temp), so each run is tagged
temp_T0_c<t/N> for t in --thresholds and scored once per tag
(depth_hi_submit.sh score). Files then carry _T0_c<c>; read c back to t with
the run's N.

Configs: configs/treevae/depth_hi/cmd/s<seed>__<cell>_<arm>.json
Runs:    outputs/depth_hi/s<seed>/<cohort>/<cell>_<arm>
Manifest: experiments/depth_hi_runs.tsv (source_run_dir is the seed-free key
outputs/depth_hi/<cohort>/<cell>_<arm>).

    $PY experiments/gen_cmd_depth_hi.py --check
    $PY experiments/gen_cmd_depth_hi.py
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

from treevae.loader import bundle_signature  # noqa: E402

OUT_MANIFEST = "experiments/depth_hi_runs.tsv"
CFG_DIR = "configs/treevae/depth_hi/cmd"
OUT_ROOT = "outputs/depth_hi"
COHORTS = ("combined4", "combined10", "disease_nonnewborn", "healthy_nonnewborn")
TEMPLATES = {   # cell stem (after "<cohort>_") -> template directory
    "dm_uzmhattn": "configs/treevae/sec331_100k_rootdepth/cmd",
    "dtm_uzmhattn": "configs/treevae/sec331_100k_rootdepth/cmd",
    "ln_glasso1_uzmhattn": "configs/treevae/sec331_100k_rootdepth/cmd",
    "ltn_glasso1_uzmhattn": "configs/treevae/sec331_100k_rootdepth/cmd",
    "pln_lowrank_uzmhattn": "configs/treevae/sec331_100k_rootdepth_pln/cmd",
    "plntree_lowrank_uzmhattn": "configs/treevae/sec331_100k_rootdepth_pln/cmd",
}
DEPTHS = {"N1m": 1_000_000, "N10m": 10_000_000, "N50m": 50_000_000, "N100m": 100_000_000}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--thresholds", default="10,100,1000",
                    help="detection thresholds t in reads (generation only)")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--check", action="store_true", help="print counts, write nothing")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    thresholds = [float(t) for t in args.thresholds.split(",")]

    files, manifest = {}, []
    for cohort in COHORTS:
        for stem, tdir in TEMPLATES.items():
            tpl = ROOT / tdir / f"{cohort}_{stem}_Nfixed1m.json"
            src = json.loads(tpl.read_text())
            if src.get("holdout") or src.get("loader", "cmd") != "cmd":
                raise SystemExit(f"{tpl}: unexpected holdout or non-cMD template")
            cell = f"{cohort}_{stem}"
            for seed in seeds:
                for arm, n in DEPTHS.items():
                    cfg = dict(src)
                    cfg["count_depth"] = n
                    cfg["holdout"] = {"test_frac": args.test_frac, "seed": seed}
                    cfg["train_seed"] = seed
                    out_dir = f"{OUT_ROOT}/s{seed}/{cohort}/{cell}_{arm}"
                    cfg["out_dir"] = out_dir
                    cfg["_depth_hi"] = {"arm": arm, "count_depth": n,
                                        "template": str(tpl.relative_to(ROOT)),
                                        "thresholds_reads": thresholds}
                    cfg["_comment"] = (f"cMD HIGH-DEPTH sweep, count_depth={n}, held-out "
                                       f"s{seed} of {tpl.relative_to(ROOT)} -- see "
                                       "experiments/gen_cmd_depth_hi.py")
                    path = ROOT / CFG_DIR / f"s{seed}__{cell}_{arm}.json"
                    files[path] = cfg
                    bundle = hashlib.sha1(bundle_signature(cfg).encode()).hexdigest()[:10]
                    tags = ["depth_hi", arm] + [f"temp_T0_c{t / n:g}" for t in thresholds]
                    manifest.append((out_dir, bundle, str(path.relative_to(ROOT)),
                                     ",".join(tags), str(seed),
                                     f"{OUT_ROOT}/{cohort}/{cell}_{arm}", arm))

    dup = [p for p, c in Counter(m[0] for m in manifest).items() if c > 1]
    if dup:
        raise SystemExit(f"duplicate out_dirs: {dup[:5]}")
    cutoffs = sorted({t for m in manifest for t in m[3].split(",") if t.startswith("temp_")})
    print(f"{len(COHORTS)} cohorts x {len(TEMPLATES)} cells x {len(DEPTHS)} depths x "
          f"{len(seeds)} seeds = {len(files)} configs; {len({m[1] for m in manifest})} "
          f"distinct bundles; threshold tags: {', '.join(cutoffs)}")
    if args.check:
        return
    cfg_dir = ROOT / CFG_DIR
    extra = (set(cfg_dir.glob("*.json")) if cfg_dir.is_dir() else set()) - set(files)
    if extra:
        raise SystemExit(f"{len(extra)} configs under {CFG_DIR} are not in the new set "
                         f"(e.g. {sorted(extra)[0].name}); remove them by hand if no array "
                         "is running over that directory")
    changed = 0
    for path, cfg in files.items():
        text = json.dumps(cfg, indent=2) + "\n"
        if path.exists() and path.read_text() == text:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        changed += 1
    with (ROOT / OUT_MANIFEST).open("w") as fh:
        fh.write("# Generated by experiments/gen_cmd_depth_hi.py -- cMD high fixed-depth "
                 "sweep, held out.\n")
        fh.write("run_dir\tbundle\tconfig\ttags\tseed\tsource_run_dir\tarm\n")
        for m in manifest:
            fh.write("\t".join(m) + "\n")
    print(f"wrote {changed} configs ({len(files) - changed} unchanged) under {CFG_DIR}; "
          f"manifest {OUT_MANIFEST}")


if __name__ == "__main__":
    main()

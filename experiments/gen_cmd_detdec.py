#!/usr/bin/env python
"""Deterministic-decoder arm of the homogeneous-healthy experiment
(experiments/gen_cmd_nodec.py), held out 70/30, seeds 0-4.

A deterministic decoder pushes the Normal latent straight to the sample's
parameters: u ~ N(m, diag(v)) (learned), z = u (+ u->z), and

    LN   p   = softmax(f(z))             x ~ Multinomial(N, p)
    LTN  psi = f(z), split = sigmoid(psi) x ~ binomial cascade
    PLN  log rate = f(z)                  x_k ~ Poisson(exp(log rate))

with f the usual neural decoder and NO stochastic output layer: the residual
eps is identically zero (*_cov="none", model.ZeroResidual), so the only noise
after the latent is count sampling. It differs from the neural-decoder arm of
gen_cmd_nodec.py (mlpdec, rank-8 eps covariance) in exactly that one place,
and shares everything else: the three studies and their pinned taxa, the
learned Gaussian prior, 100,000 reads, the gate off.

DM and DTM are not separate arms: without their Dirichlet / Beta draw the
composition is a deterministic multinomial / tree-binomial in z -- the same
models as deterministic LN / LTN. PLN-Tree's chain has no residual to remove.

Datasets and u->z as in gen_cmd_nodec.py: each study alone (unconditional) and
the three pooled with u->z none / linear / film / mhattn. 21 cells x seeds.
Configs: configs/treevae/detdec/cmd/s<seed>__<cell>.json
Runs:    outputs/detdec/s<seed>/<dataset>/<cell>
Manifest: experiments/detdec_runs.tsv

Scoring includes hard generation thresholds of 10, 100 and 1000 expected
reads at N=100000, in addition to the unthresholded baseline.

    $PY experiments/gen_cmd_detdec.py [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_cmd_nodec import DATASETS, SRC, TAXA_FILE, UZ_POOLED  # noqa: E402
from treevae.loader import bundle_signature  # noqa: E402

SWEEP = "detdec"
FAMILIES = {   # family -> (template stem, residual key)
    "ln": ("ln_lowrank_uzmhattn", "logit_cov"),
    "ltn": ("ltn_lowrank_uzmhattn", "psi_cov"),
    "pln": ("pln_lowrank_uzmhattn", "phi_cov"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    taxa = json.loads((ROOT / TAXA_FILE).read_text())
    files, manifest = {}, []
    for ds, studies in DATASETS.items():
        uzs = UZ_POOLED if ds == "pooled" else ["uncond"]
        for fam, (stem, cov_key) in FAMILIES.items():
            template = json.loads((ROOT / SRC.format(stem)).read_text())
            for uz in uzs:
                cell = f"hh3_{ds}_{fam}_detdec_{uz}"
                for seed in seeds:
                    cfg = dict(template)
                    cfg.update(include_studies=studies, taxa_override=taxa,
                               u_prior="learned_gaussian", free_bits=0.0, zero_inflated=False,
                               decoder="mlp", unconditional_sn=(uz == "uncond"),
                               uz_type=("mhattn" if uz == "uncond" else uz),
                               holdout={"test_frac": args.test_frac, "seed": seed},
                               train_seed=seed)
                    cfg[cov_key] = "none"
                    if fam == "ltn":
                        cfg["psi_cov_effect"] = False
                    cfg.pop("uz_kwargs", None)
                    out_dir = f"outputs/{SWEEP}/s{seed}/{ds}/{cell}"
                    cfg["out_dir"] = out_dir
                    cfg["_detdec"] = {"dataset": ds, "family": fam, "uz": uz,
                                      "template": SRC.format(stem)}
                    cfg["_comment"] = (f"DETERMINISTIC-decoder {fam} ({cov_key}=none) on {ds} "
                                       f"({'+'.join(studies)}), u->z {uz}, held-out s{seed} -- "
                                       "see experiments/gen_cmd_detdec.py")
                    path = ROOT / f"configs/treevae/{SWEEP}/cmd/s{seed}__{cell}.json"
                    files[path] = cfg
                    bundle = hashlib.sha1(bundle_signature(cfg).encode()).hexdigest()[:10]
                    manifest.append((out_dir, bundle, str(path.relative_to(ROOT)),
                                     f"{SWEEP},{ds},detdec,{uz},temp_T0_c0.0001,temp_T0_c0.001,temp_T0_c0.01", str(seed),
                                     f"outputs/{SWEEP}/{ds}/{cell}", f"{ds}/detdec"))
    print(f"{len(files) // len(seeds)} cells x {len(seeds)} seeds = {len(files)} configs; "
          f"{len({m[1] for m in manifest})} distinct bundles")
    if args.check:
        return
    for path, cfg in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + "\n")
    with (ROOT / f"experiments/{SWEEP}_runs.tsv").open("w") as fh:
        fh.write("# Generated by experiments/gen_cmd_detdec.py -- deterministic decoder, "
                 "homogeneous healthy studies, held out.\n")
        fh.write("run_dir\tbundle\tconfig\ttags\tseed\tsource_run_dir\tarm\n")
        for m in manifest:
            fh.write("\t".join(m) + "\n")
    print(f"wrote {len(files)} configs under configs/treevae/{SWEEP}/cmd; manifest "
          f"experiments/{SWEEP}_runs.tsv")


if __name__ == "__main__":
    main()

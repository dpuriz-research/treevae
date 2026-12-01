#!/usr/bin/env python
"""Decoder-free vs neural-decoder models on homogeneous healthy studies,
one study at a time and pooled, held out 70/30, seeds 0-4.

DATASETS. Three studies from the healthy_nonnewborn cohort chosen for as little
experimental and biological variation as possible: the same platform (Illumina
HiSeq) and DNA extraction kit (Qiagen), westernized healthy adults. Measured on
the healthy cohort's compositions (study R^2 on Bray-Curtis, 300 rows/study):
these three give 0.070, against 0.105 with HMP_2012 added (its rows sit
0.77-0.86 BC from the rest) and 0.153 for a mixed reference set.
    LifeLinesDeep_2016 (NLD, n~1135)  MehtaRS_2018 (USA, ~308)  XieH_2016 (GBR, ~169)
Each is a dataset alone (one batch, so unconditional by construction) and the
three pooled (three batches). Every dataset uses the POOLED set's taxa
(taxa_override, written to assets/taxa_hh3.json), so a single-study run and its
pooled counterpart score the same features.

MODELS. Decoder-free (decoder="none", treevae.nodec: z is the likelihood's
parameter vector) for DM, DTM, LN, LTN, PLN, and the neural-decoder twin of
each (+ PLN-Tree, which has no decoder-free form). Everything but the decoder
uses the same settings between a pair except the latent dimension: decoder-free
latents have one coordinate per likelihood parameter (K or K-1), whereas the
neural decoder retains the template's low-dimensional latent. Shared settings
are the healthy cohort's Table-7/4 cell for the family
(LN/LTN/PLN rank-8 eps covariance, PLN-Tree rank-8 chain), a learned Gaussian
prior on u (a decoder-free model has no other way to learn its mean and
scale), 100,000 reads, gate off.

u->z. Single studies: none (unconditional). Pooled: none (unconditional_sn),
linear, film, mhattn.

77 cells x seeds = 385 runs.
Configs: configs/treevae/nodec/cmd/s<seed>__<cell>.json
Runs:    outputs/nodec/s<seed>/<dataset>/<cell>
Manifest: experiments/nodec_runs.tsv

    $PY experiments/gen_cmd_nodec.py [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from treevae.loader import bundle_signature, load_bundle  # noqa: E402

SWEEP = "nodec"
SRC = "configs/treevae/sec331_100k/cmd/healthy_nonnewborn_{}.json"
STUDIES = ["LifeLinesDeep_2016", "MehtaRS_2018", "XieH_2016"]
DATASETS = {"LLD": ["LifeLinesDeep_2016"], "Mehta": ["MehtaRS_2018"],
            "Xie": ["XieH_2016"], "pooled": STUDIES}
FAMILIES = {   # family -> (template stem, has a decoder-free form)
    "dm": ("dm_uzmhattn", True), "dtm": ("dtm_uzmhattn", True),
    "ln": ("ln_lowrank_uzmhattn", True), "ltn": ("ltn_lowrank_uzmhattn", True),
    "pln": ("pln_lowrank_uzmhattn", True), "plntree": ("plntree_lowrank_uzmhattn", False),
}
UZ_POOLED = ["uncond", "linear", "film", "mhattn"]
TAXA_FILE = "assets/taxa_hh3.json"


def pooled_taxa(template: dict) -> list:
    """The pooled dataset's own prevalence selection, computed once and cached."""
    path = ROOT / TAXA_FILE
    if path.exists():
        return json.loads(path.read_text())
    cfg = dict(template, include_studies=STUDIES)
    taxa = list(load_bundle(cfg, ROOT)["taxa"])
    path.write_text(json.dumps(taxa, indent=1) + "\n")
    print(f"wrote {TAXA_FILE}: {len(taxa)} taxa")
    return taxa


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    templates = {f: json.loads((ROOT / SRC.format(stem)).read_text())
                 for f, (stem, _) in FAMILIES.items()}
    taxa = pooled_taxa(templates["dm"])
    files, manifest = {}, []
    for ds, studies in DATASETS.items():
        uzs = UZ_POOLED if ds == "pooled" else ["uncond"]
        for fam, (stem, has_nodec) in FAMILIES.items():
            for dec in (["nodec", "mlpdec"] if has_nodec else ["mlpdec"]):
                for uz in uzs:
                    cell = f"hh3_{ds}_{fam}_{dec}_{uz}"
                    for seed in seeds:
                        cfg = dict(templates[fam])
                        cfg.update(include_studies=studies, taxa_override=taxa,
                                   u_prior="learned_gaussian", free_bits=0.0,
                                   zero_inflated=False,
                                   decoder="none" if dec == "nodec" else "mlp",
                                   unconditional_sn=(uz == "uncond"),
                                   uz_type=("mhattn" if uz == "uncond" else uz),
                                   holdout={"test_frac": args.test_frac, "seed": seed},
                                   train_seed=seed)
                        if fam == "ltn":
                            cfg["psi_cov_effect"] = False
                        cfg.pop("uz_kwargs", None)
                        out_dir = f"outputs/{SWEEP}/s{seed}/{ds}/{cell}"
                        cfg["out_dir"] = out_dir
                        cfg["_nodec"] = {"dataset": ds, "family": fam, "decoder": dec,
                                         "uz": uz, "template": SRC.format(stem)}
                        cfg["_comment"] = (f"{'DECODER-FREE' if dec == 'nodec' else 'neural-decoder'} "
                                           f"{fam} on {ds} ({'+'.join(studies)}), u->z {uz}, "
                                           f"held-out s{seed} -- see experiments/gen_cmd_nodec.py")
                        path = ROOT / f"configs/treevae/{SWEEP}/cmd/s{seed}__{cell}.json"
                        files[path] = cfg
                        bundle = hashlib.sha1(bundle_signature(cfg).encode()).hexdigest()[:10]
                        manifest.append((out_dir, bundle, str(path.relative_to(ROOT)),
                                         f"{SWEEP},{ds},{dec},{uz}", str(seed),
                                         f"outputs/{SWEEP}/{ds}/{cell}", f"{ds}/{dec}"))
    n_cells = len(files) // len(seeds)
    print(f"{n_cells} cells x {len(seeds)} seeds = {len(files)} configs; "
          f"{len({m[1] for m in manifest})} distinct bundles; {len(taxa)} pinned taxa")
    if args.check:
        return
    for path, cfg in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + "\n")
    with (ROOT / f"experiments/{SWEEP}_runs.tsv").open("w") as fh:
        fh.write("# Generated by experiments/gen_cmd_nodec.py -- decoder-free vs neural, "
                 "homogeneous healthy studies, held out.\n")
        fh.write("run_dir\tbundle\tconfig\ttags\tseed\tsource_run_dir\tarm\n")
        for m in manifest:
            fh.write("\t".join(m) + "\n")
    print(f"wrote {len(files)} configs under configs/treevae/{SWEEP}/cmd; manifest "
          f"experiments/{SWEEP}_runs.tsv")


if __name__ == "__main__":
    main()

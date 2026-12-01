#!/usr/bin/env python
"""Decoder-free vs neural-decoder models on each combined4 study alone.

The four combined4 studies (VatanenT_2016, HMP_2019_ibdmdb, YachidaS_2019,
JieZ_2017), each fit as its own one-batch dataset (unconditional), held out
70/30, seeds 0-4. Companion to gen_cmd_nodec.py (LifeLinesDeep, Mehta, Xie):
together the two give seven single studies with identical model settings.

Matching gen_cmd_nodec.py exactly except for the data:
  * model settings come from the healthy_nonnewborn sec331_100k templates that
    gen_cmd_nodec.py uses (latent 16, hidden 128, batch 256, LN/LTN/PLN rank-8
    eps covariance, PLN-Tree rank-8 chain);
  * data filters come from the combined4 template (no healthy-only or age
    filter, which would drop Vatanen's infants and the three disease studies);
  * learned Gaussian prior on u, free_bits 0, gate off, 100,000 reads;
  * decoder="none" for DM/DTM/LN/LTN/PLN plus the neural twin of each, and
    neural PLN-Tree (no decoder-free form).
Every study is pinned to combined4's own taxon selection (taxa_override,
cached in assets/taxa_c4.json), so the four score the same features.

44 cells x 5 seeds = 220 runs.
Configs:  configs/treevae/c4nodec/cmd/s<seed>__<cell>.json
Runs:     outputs/c4nodec/s<seed>/<dataset>/<cell>
Manifest: experiments/c4nodec_runs.tsv   (SWEEP=c4nodec ./experiments/sweep_submit.sh)

    $PY experiments/gen_c4_nodec.py [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from treevae.loader import bundle_signature, load_bundle  # noqa: E402
from gen_cmd_nodec import FAMILIES, SRC as MODEL_SRC  # noqa: E402

SWEEP = "c4nodec"
DATA_SRC = "configs/treevae/sec331_100k/cmd/combined4_{}.json"
DATASETS = {"Vatanen": ["VatanenT_2016"], "HMP": ["HMP_2019_ibdmdb"],
            "Yachida": ["YachidaS_2019"], "JieZ": ["JieZ_2017"]}
#: data-defining keys taken from the combined4 template; everything else
#: (architecture, optimisation, likelihood) from the healthy template.
DATA_KEYS = ("include_studies", "row_filter_col", "row_filter_vals", "row_filter_diseases",
             "batch_presence_combine")
TAXA_FILE = "assets/taxa_c4.json"


def c4_taxa(template: dict) -> list:
    path = ROOT / TAXA_FILE
    if path.exists():
        return json.loads(path.read_text())
    taxa = list(load_bundle(template, ROOT)["taxa"])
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
    model_t = {f: json.loads((ROOT / MODEL_SRC.format(stem)).read_text())
               for f, (stem, _) in FAMILIES.items()}
    data_t = {f: json.loads((ROOT / DATA_SRC.format(stem)).read_text())
              for f, (stem, _) in FAMILIES.items()}
    taxa = c4_taxa(data_t["dm"])
    files, manifest = {}, []
    for ds, studies in DATASETS.items():
        for fam, (stem, has_nodec) in FAMILIES.items():
            for dec in (["nodec", "mlpdec"] if has_nodec else ["mlpdec"]):
                cell = f"c4_{ds}_{fam}_{dec}_uncond"
                for seed in seeds:
                    cfg = dict(model_t[fam])
                    for k in DATA_KEYS:
                        cfg.pop(k, None)
                        if k in data_t[fam]:
                            cfg[k] = data_t[fam][k]
                    cfg.update(include_studies=studies, taxa_override=taxa,
                               u_prior="learned_gaussian", free_bits=0.0, zero_inflated=False,
                               decoder="none" if dec == "nodec" else "mlp",
                               unconditional_sn=True, uz_type="mhattn",
                               holdout={"test_frac": args.test_frac, "seed": seed},
                               train_seed=seed)
                    if fam == "ltn":
                        cfg["psi_cov_effect"] = False
                    cfg.pop("uz_kwargs", None)
                    out_dir = f"outputs/{SWEEP}/s{seed}/{ds}/{cell}"
                    cfg["out_dir"] = out_dir
                    cfg["_c4nodec"] = {"dataset": ds, "family": fam, "decoder": dec,
                                       "model_template": MODEL_SRC.format(stem),
                                       "data_template": DATA_SRC.format(stem)}
                    cfg["_comment"] = (f"{'DECODER-FREE' if dec == 'nodec' else 'neural-decoder'} "
                                       f"{fam} on {ds} ({studies[0]}) alone, held-out s{seed} "
                                       "-- see experiments/gen_c4_nodec.py")
                    path = ROOT / f"configs/treevae/{SWEEP}/cmd/s{seed}__{cell}.json"
                    files[path] = cfg
                    bundle = hashlib.sha1(bundle_signature(cfg).encode()).hexdigest()[:10]
                    manifest.append((out_dir, bundle, str(path.relative_to(ROOT)),
                                     f"{SWEEP},{ds},{dec},uncond", str(seed),
                                     f"outputs/{SWEEP}/{ds}/{cell}", f"{ds}/{dec}"))
    n_cells = len(files) // len(seeds)
    print(f"{n_cells} cells x {len(seeds)} seeds = {len(files)} configs; "
          f"{len({m[1] for m in manifest})} distinct bundles; {len(taxa)} pinned taxa")
    if args.check:
        return
    for path, cfg in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(cfg, indent=2) + "\n"
        if path.exists():
            assert path.read_text() == text, f"{path} exists with different content"
        path.write_text(text)
    with (ROOT / f"experiments/{SWEEP}_runs.tsv").open("w") as fh:
        fh.write("# Generated by experiments/gen_c4_nodec.py -- decoder-free vs neural, "
                 "each combined4 study alone, held out.\n")
        fh.write("run_dir\tbundle\tconfig\ttags\tseed\tsource_run_dir\tarm\n")
        for m in manifest:
            fh.write("\t".join(m) + "\n")
    print(f"wrote {len(files)} configs under configs/treevae/{SWEEP}/cmd; manifest "
          f"experiments/{SWEEP}_runs.tsv")


if __name__ == "__main__":
    main()

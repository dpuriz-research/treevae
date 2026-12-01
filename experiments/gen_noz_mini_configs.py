#!/usr/bin/env python
"""No-z-space mini cohorts: does LTN's prior covariance deficit survive without
the u->z batch residual?

Two healthy, non-newborn mini cohorts, both trained UNCONDITIONAL (no u->z
module, level-1 encoder; ``unconditional_sn: true``):
  lld    LifeLinesDeep_2016, the largest study in healthy_nonnewborn (1,135)
  west5  the five healthy_nonnewborn studies closest to each other in u-space
         (DTM/LTN/PLN-Tree posterior means) AND in composition (CLR, Bray-Curtis),
         by mean pairwise energy distance over all 5-sets of studies with >=100
         samples: AsnicarF_2021, MehtaRS_2018, MetaCardis_2020_a, NielsenHB_2014,
         ZeeviD_2015 (all Western adults, 2,776 samples)
plus a WITH-z control on west5 (the usual mhattn u->z residual), so the
no-z effect is read on identical data.

Families x regularisation (the thesis's own knobs):
  DM, DTM          free_bits = 0.25
  LN, LTN, PLN     psi/logit/phi covariance: lowrank (reference), glasso
                   lambda = 1, 10, 100
  PLN-Tree         chain_cov diag (glasso is refused for a transition kernel)
Seeds 0-2, held out 70/30 by study, real per-sample depth (count_depth=n_reads),
all copied from the s0 nreads healthy_nonnewborn depth-rerun configs.

Writes configs/treevae/noz_mini/*.json and configs/treevae/noz_mini/_all.txt
(one path per line, the CFGLIST for gold.sbatch). Out dirs:
outputs/noz_mini/s<seed>/<cohort>_<arm>/<name>.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "configs/treevae/depth_rerun/cmd"
DST = ROOT / "configs/treevae/noz_mini"
BASE = "s0__nreads__sec331_100k__healthy_nonnewborn_{}.json"

COHORTS = {
    "lld": ["LifeLinesDeep_2016"],
    "west5": ["AsnicarF_2021", "MehtaRS_2018", "MetaCardis_2020_a",
              "NielsenHB_2014", "ZeeviD_2015"],
}
ARMS = {"lld": ["noz"], "west5": ["noz", "z"]}
CELLS = (["dm_uzmhattn", "dtm_uzmhattn", "plntree_diag_uzmhattn"]
         + [f"{f}_{c}_uzmhattn" for f in ("ln", "ltn", "pln")
            for c in ("lowrank", "glasso1", "glasso10", "glasso100")])
SEEDS = (0, 1, 2)
LATENT_DIM = 12        # the combined4-sized default (cohorts here are 1.1k / 2.8k)


def main():
    DST.mkdir(parents=True, exist_ok=True)
    paths = []
    for cohort, studies in COHORTS.items():
        for arm in ARMS[cohort]:
            for cell in CELLS:
                src = json.loads((SRC / BASE.format(cell)).read_text())
                for seed in SEEDS:
                    c = copy.deepcopy(src)
                    c.pop("_depth_rerun", None)
                    name = f"{cohort}_{arm}_{cell.replace('_uzmhattn', '')}"
                    c["include_studies"] = list(studies)
                    c["unconditional_sn"] = arm == "noz"
                    c["latent_dim"] = LATENT_DIM
                    if c["model"] in ("dm_tree", "dm_flat"):
                        c["free_bits"] = 0.25
                    c["holdout"] = {"test_frac": 0.3, "seed": seed}
                    c["train_seed"] = seed
                    c["out_dir"] = f"outputs/noz_mini/s{seed}/{cohort}_{arm}/{name}"
                    c["_comment"] = (f"NO-Z MINI COHORT {cohort}/{arm}, seed {seed}, from "
                                     f"{BASE.format(cell)} -- experiments/gen_noz_mini_configs.py")
                    p = DST / f"s{seed}__{name}.json"
                    p.write_text(json.dumps(c, indent=1))
                    paths.append(str(p.relative_to(ROOT)))
    (DST / "_all.txt").write_text("\n".join(paths) + "\n")
    print(f"{len(paths)} configs -> {DST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate the dimension-10 Dirichlet prior experiment for sec331_100k.

Every arm starts from the same Chapter 3 reference architecture:

* LN/LTN/PLN: GL(lambda=1), mhattn
* PLN-Tree: full transition covariance, mhattn
* DM/DTM: conjugate likelihood, mhattn

Only the latent prior changes. All three arms give u ten components (the
9-dimensional simplex):

* udir10:       p(u) = Dirichlet(1, ..., 1), ten entries
* udirlearn10:  p(u) = Dirichlet(alpha_0), ten learned concentrations
* uvampdir10:   p(u) = 1/K sum_k Dirichlet(alpha(pseudo_k)), K=100

The posterior is Dirichlet in every arm, so the KL has finite matching support.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
COHORTS = ("combined4", "combined10", "disease_nonnewborn",
           "healthy_nonnewborn", "hmc_qc")
FAMILIES = ("dm", "dtm", "ln", "ltn", "pln", "plntree")
ARMS = {
    "udir10": {"u_prior": "dirichlet"},
    "udirlearn10": {"u_prior": "learned_dirichlet"},
    "uvampdir10": {
        "u_prior": "vamp_dirichlet",
        "n_pseudo": 100,
        "pseudo_cov": "marginal",
    },
}


def group(cohort: str) -> str:
    return "hmc" if cohort == "hmc_qc" else "cmd"


def reference_name(cohort: str, family: str) -> str:
    if family in ("dm", "dtm"):
        return f"{cohort}_{family}_uzmhattn"
    # Must match CONDITIONER_COV in gen_sec331_configs.py. Rank-8 low-rank is
    # reserved for the covariance experiment itself (axis A) and is NOT pinned
    # as a reference anywhere else, so PLN-Tree -- for which graphical lasso is
    # undefined, being a per-level transition kernel -- takes "full" here.
    covariance = "full" if family == "plntree" else "glasso1"
    return f"{cohort}_{family}_{covariance}_uzmhattn"


def build(run_root: str, arms: list[str]):
    cells = []
    for cohort in COHORTS:
        for family in FAMILIES:
            ref = reference_name(cohort, family)
            src = (ROOT / "configs" / "treevae" / "sec331_100k" /
                   group(cohort) / f"{ref}.json")
            if not src.exists():
                raise FileNotFoundError(f"missing sec331_100k reference: {src}")
            base = json.loads(src.read_text())
            if base.get("u_prior", "standard") != "standard":
                raise ValueError(f"{src}: reference u_prior is not standard")
            if base.get("uz_type") != "mhattn":
                raise ValueError(f"{src}: reference conditioner is not mhattn")

            for arm in arms:
                cfg = dict(base)
                cfg.update(ARMS[arm])
                cfg["latent_dim"] = 10
                cfg["enc_cov"] = "diag"
                cfg["free_bits"] = 0.0
                cfg.pop("enc_cov_rank", None)
                cfg.pop("u_prior_components", None)
                cfg.pop("u_prior_min_logvar", None)
                if arm != "uvampdir10":
                    cfg.pop("n_pseudo", None)
                    cfg.pop("pseudo_cov", None)

                name = f"{cohort}_{family}_{arm}"
                cfg["out_dir"] = f"{run_root.rstrip('/')}/{cohort}/{name}"
                cfg["_model_tag"] = family
                cfg["_section"] = "3.3.3"
                cfg["_arm"] = arm
                cfg["_comment"] = (
                    "Chapter 3.3.3 dimension-10 Dirichlet prior experiment. "
                    f"Reference={ref}; only latent_dim/u_prior change; "
                    f"arm={arm}; free_bits=0; enc_cov=diag.")
                cells.append((group(cohort), name, cfg))
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root", type=Path,
        default=Path("configs/treevae/sec331_100k_dirichlet10"))
    parser.add_argument(
        "--run-root", default="outputs/sec331_100k_dirichlet10")
    parser.add_argument(
        "--arms", default=",".join(ARMS),
        help=f"comma-separated subset of {','.join(ARMS)}")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    unknown = set(arms) - set(ARMS)
    if unknown:
        raise SystemExit(f"unknown arms: {sorted(unknown)}")
    if not arms:
        raise SystemExit("--arms selected no arms")

    cells = build(args.run_root, arms)
    counts = {"cmd": 0, "hmc": 0}
    for grp, name, cfg in cells:
        counts[grp] += 1
        path = ROOT / args.out_root / grp / f"{name}.json"
        if args.list:
            print(path.relative_to(ROOT))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cfg, indent=2) + "\n")

    for grp in ("cmd", "hmc"):
        print(f"{grp}: {counts[grp]} configs")
    print(f"total: {len(cells)} configs")


if __name__ == "__main__":
    main()

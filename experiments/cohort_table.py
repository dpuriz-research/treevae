#!/usr/bin/env python
"""Recompute thesis.tex's Table 3.1 (tab:cohorts) from the live loaders.

Seven columns: the four cMD cohorts, an unfiltered "cMD all", hmc_qc, and an
unfiltered "HMC all". Per the table's own caption the *all* columns omit the
study-size floor and the cohort filter; everything else (stool, one-per-subject
de-duplication, the depth/richness QC floors, 15% prevalence) is kept, because
those define the data rather than the cohort.

Richness / Shannon / zero fraction here are PLAIN SAMPLE MEANS -- unlike
Table 2.1, whose caption asks for per-study means. Bray-Curtis and the study
R^2 come from a seeded 2,000-sample subsample, as the caption says.

    python experiments/cohort_table.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae.loader import load_bundle                          # noqa: E402

# Bray-Curtis / within-between / PERMANOVA R^2 live in the Table 2.1 script;
# importing them keeps the two tables' definitions literally the same code.
sys.path.insert(0, str(ROOT / "experiments"))
from dataset_comparison_table import (                           # noqa: E402
    bray_curtis_matrix, permanova_r2, within_between)


#: column -> (catalog config, overrides applied on top).  The *all* columns
#: drop the study-size floor and every cohort-defining row filter.
COLUMNS = {
    "comb4":    ("configs/treevae/gold/combined4_ltn_iid_elbo.json", {}),
    "comb10":   ("configs/treevae/combined10_linear/combined10_ltn_linear_iid_elbo.json", {}),
    "dis_nn":   ("configs/treevae/gold/disease_nonnewborn_ltn_iid_elbo.json", {}),
    "hlth_nn":  ("configs/treevae/gold/healthy_nonnewborn_ltn_iid_elbo.json", {}),
    "cmd_all":  ("configs/treevae/gold/combined4_ltn_iid_elbo.json",
                 {"include_studies": None, "row_filter_col": None,
                  "row_filter_vals": None, "row_filter_diseases": None,
                  "min_study_participants": 0}),
    "hmc_qc":   ("configs/treevae/sweep_hmc_qc/hmc_qc_ltn_elbo.json", {}),
    "hmc_all":  ("configs/treevae/sweep_hmc_qc/hmc_qc_ltn_elbo.json",
                 {"min_study_samples": 0}),
}


def column_rng(name: str, seed: int):
    """A seed derived from the COLUMN NAME, not from position in the run.

    With one shared generator the subsample draw depended on how many columns
    ran before it, so `--only hmc_qc` and a full run gave different Bray-Curtis
    and R^2 for the same cohort. Deriving the seed from the name makes every
    column reproducible on its own.
    """
    return np.random.default_rng([seed, *(ord(c) for c in name)])


def summarise(bundle, batch_col, rng, subsample):
    ds = bundle["dataset"]
    counts = ds.counts.numpy()
    props = counts / counts.sum(-1, keepdims=True)
    depth = counts.sum(-1)
    md = bundle["metadata"]
    study = md[batch_col].astype(str).to_numpy()

    rich = (props > 0).sum(-1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        shan = -np.where(props > 0, props * np.log(props), 0.0).sum(-1)

    idx = np.arange(len(props))
    if len(idx) > subsample:
        idx = rng.choice(idx, subsample, replace=False)
    D = bray_curtis_matrix(props[idx])
    w, b = within_between(D, study[idx])
    r2 = permanova_r2(D, study[idx])

    _, sizes = np.unique(study, return_counts=True)
    row = {
        "N": int(len(props)), "studies": int(len(sizes)), "K": int(props.shape[1]),
        "med_per_study": float(np.median(sizes)),
        "med_depth": float(np.median(depth)),
        "richness": float(rich.mean()), "shannon": float(shan.mean()),
        "zero": float((props == 0).mean()),
        "bc_within": w, "bc_between": b, "r2": r2,
    }
    # Country: cMD names it `country`; HMC carries the ISO-3166 code in `iso`
    # (its `geo_loc_name` is free text -- "japan", "japan:tokyo, shinjuku",
    # "missing" -- and counting that gives 454 "countries"). HMC genuinely has
    # no disease or age metadata, so those stay absent and print as dashes,
    # but country is NOT one of the things it lacks.
    if "country" in md.columns:
        vals = sorted(md["country"].dropna().astype(str).unique())
        row["countries"] = len(vals)
        row["country_list"] = vals
    elif "iso" in md.columns:
        vals = sorted(md["iso"].dropna().astype(str).unique())
        row["countries"] = len(vals)
        row["country_list"] = vals
    if "disease" in md.columns:
        row["healthy"] = float((md["disease"].astype(str) == "healthy").mean())
    if "age_category" in md.columns:
        row["newborns"] = int((md["age_category"].astype(str) == "newborn").sum())
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subsample", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=ROOT / "thesis_assets" / "table_3_1.json")
    p.add_argument("--only", help="comma-separated column names")
    args = p.parse_args()
    want = args.only.split(",") if args.only else list(COLUMNS)
    # Merge rather than clobber, so --only can top up an existing run.
    out = (json.loads(args.out.read_text())
           if args.only and args.out.exists() else {})
    for name in want:
        cfg_path, overrides = COLUMNS[name]
        cfg = json.loads((ROOT / cfg_path).read_text())
        for k, v in overrides.items():
            if v is None:
                cfg.pop(k, None)
            else:
                cfg[k] = v
        print(f"=== {name} ({cfg_path}) ===", flush=True)
        bundle = load_bundle(cfg, ROOT)
        out[name] = summarise(bundle, cfg.get("batch_col", "study_name"),
                              column_rng(name, args.seed), args.subsample)
        print(name, json.dumps(out[name]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

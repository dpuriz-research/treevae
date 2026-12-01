#!/usr/bin/env python
"""Recompute thesis.tex's Table 2.1 (tab:dataset-comparison) from the LIVE
loaders and emit it as LaTeX.

The shipped table was stale in a way that mattered: its HMC column reported
"Read depth: fixed at 100,000", which contradicted sec 3.2.2's own statement
that HMC's summed absolute abundances ARE N_n -- and which was true only
because `count_depth="observed"` was rejected by every model constructor, so
the runs behind that column were trained at a fixed depth. Both sources now
use each row's own real depth.

Definitions follow the table's caption exactly:
  * stool only; per-sample QC depth >= 5,000 and richness >= 10;
  * cMD: studies with >= 50 unique participants. HMC has no per-sample subject
    id, so its floor is >= MIN_STUDY_SAMPLES samples surviving QC;
  * taxa at >= 15% global prevalence over the retained samples;
  * NO longitudinal de-duplication -- this table describes the DATASETS, not
    the modelled cohorts (Table 3.1 is the deduplicated view);
  * "per-study means averaged with equal weight over studies" for richness,
    Shannon and zero fraction, exactly as the caption says.

Bray-Curtis within/between and the study R^2 are computed on a seeded
subsample (--subsample, default 2000) because both are O(n^2).

    python experiments/dataset_comparison_table.py
    python experiments/dataset_comparison_table.py --min-study-samples 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae.data import build_dataset                          # noqa: E402
from treevae.hmc import build_hmc_dataset, NON_STOOL_SITE_KEYWORDS  # noqa: E402


def bray_curtis_matrix(P: np.ndarray, block: int = 512) -> np.ndarray:
    n = len(P)
    D = np.empty((n, n), dtype=np.float32)
    for i in range(0, n, block):
        a = P[i:i + block]
        num = np.abs(a[:, None, :] - P[None, :, :]).sum(-1)
        den = (a[:, None, :] + P[None, :, :]).sum(-1)
        D[i:i + block] = num / np.clip(den, 1e-12, None)
    return D


def within_between(D: np.ndarray, g: np.ndarray):
    """Mean BC among same-study pairs, and from each study to everything else,
    averaged with equal weight over studies."""
    win, btw = [], []
    for lab in np.unique(g):
        m = g == lab
        if m.sum() < 2:
            continue
        sub = D[np.ix_(m, m)]
        win.append((sub.sum() - np.trace(sub)) / (m.sum() * (m.sum() - 1)))
        btw.append(D[np.ix_(m, ~m)].mean())
    return float(np.mean(win)), float(np.mean(btw))


def permanova_r2(D: np.ndarray, g: np.ndarray) -> float:
    """Distance-based R^2: 1 - SS_within/SS_total, with
    SS_total = sum_{i<j} d_ij^2 / n  and  SS_within summed per group."""
    D2 = D.astype(np.float64) ** 2
    n = len(D2)
    ss_total = D2[np.triu_indices(n, 1)].sum() / n
    ss_within = 0.0
    for lab in np.unique(g):
        idx = np.flatnonzero(g == lab)
        if len(idx) < 2:
            continue
        sub = D2[np.ix_(idx, idx)]
        ss_within += sub[np.triu_indices(len(idx), 1)].sum() / len(idx)
    return float(1.0 - ss_within / ss_total)


def summarise(props, depth, study, name, rng, subsample):
    rich = (props > 0).sum(-1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        shan = -np.where(props > 0, props * np.log(props), 0.0).sum(-1)
    zero = (props == 0).mean(-1)
    df = pd.DataFrame({"study": study, "rich": rich, "shan": shan, "zero": zero})
    per_study = df.groupby("study").mean()
    sizes = df.groupby("study").size()

    idx = np.arange(len(props))
    if len(idx) > subsample:
        idx = rng.choice(idx, subsample, replace=False)
    D = bray_curtis_matrix(props[idx])
    w, b = within_between(D, np.asarray(study)[idx])
    r2 = permanova_r2(D, np.asarray(study)[idx])

    return {
        "name": name,
        "N": int(len(props)),
        "studies": int(len(sizes)),
        "K": int(props.shape[1]),
        "spm_min": int(sizes.min()), "spm_med": float(sizes.median()),
        "spm_max": int(sizes.max()),
        "richness": float(per_study["rich"].mean()),
        "shannon": float(per_study["shan"].mean()),
        "zero": float(per_study["zero"].mean()),
        "bc_within": w, "bc_between": b, "r2": r2,
        "depth_min": float(np.min(depth)), "depth_med": float(np.median(depth)),
        "depth_max": float(np.max(depth)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--min-study-participants", type=int, default=50)
    p.add_argument("--min-study-samples", type=int, default=50,
                   help="HMC's floor; it has no per-sample subject id")
    p.add_argument("--min-prevalence", type=float, default=0.15)
    p.add_argument("--min-depth", type=int, default=5_000)
    p.add_argument("--min-richness", type=int, default=10)
    p.add_argument("--subsample", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=ROOT / "thesis_assets" / "table_2_1.tex")
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    print("building cMD ...", flush=True)
    cmd = build_dataset(
        data_dir=ROOT / "curatedMetagenomicData_output",
        tree_path=ROOT / "assets" / "metaphlan3_tree.nwk",
        min_prevalence=args.min_prevalence, body_site="stool",
        count_depth="n_reads", min_real_depth=args.min_depth,
        min_richness=args.min_richness, seed=args.seed,
        min_study_participants=args.min_study_participants,
        one_per_subject=False, batch_col="study_name", label_col="disease")
    c_counts = cmd["dataset"].counts.numpy()
    c_props = c_counts / c_counts.sum(-1, keepdims=True)
    c_md = cmd["metadata"]
    c_row = summarise(c_props, c_counts.sum(-1),
                      c_md["study_name"].to_numpy(), "cMD", rng, args.subsample)
    c_row["countries"] = int(c_md["country"].nunique())
    c_row["meta_cols"] = int(c_md.shape[1])

    print("building HMC (two-pass over the full table -- slow) ...", flush=True)
    hmc = build_hmc_dataset(
        data_dir=ROOT / "hmc_data", min_prevalence=args.min_prevalence,
        sample_type="stool", sample_type_exclude=NON_STOOL_SITE_KEYWORDS,
        min_depth=args.min_depth, min_richness=args.min_richness,
        count_depth="observed", seed=args.seed,
        min_study_samples=args.min_study_samples,
        tree_mode="denovo", tree_path=ROOT / "assets" / "hmc_denovo_tree.nwk",
        batch_col="project")
    h_counts = hmc["dataset"].counts.numpy()
    h_props = h_counts / h_counts.sum(-1, keepdims=True)
    h_md = hmc["metadata"]
    h_row = summarise(h_props, h_counts.sum(-1),
                      h_md["project"].to_numpy(), "HMC", rng, args.subsample)
    # `iso` is the ISO-3166 country code; `geo_loc_name` is free text
    # ("japan", "japan:tokyo, shinjuku", "missing") and counting its distinct
    # values gives 454 "countries", which is why this uses iso instead.
    h_row["countries"] = int(h_md["iso"].dropna().nunique()) \
        if "iso" in h_md.columns else -1
    h_row["meta_cols"] = int(h_md.shape[1])

    out_json = args.out.with_suffix(".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"cmd": c_row, "hmc": h_row,
                                    "args": vars(args) | {"out": str(args.out)}},
                                   indent=2, default=str) + "\n")
    print(json.dumps({"cmd": c_row, "hmc": h_row}, indent=2))
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()

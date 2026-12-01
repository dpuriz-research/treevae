"""Aggregate equal-study predictive scores across saved splits and paired study contrasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def aggregate(path, pairs):
    dfs = []
    for seed in range(5):
        run = path / f"s{seed}"
        receipt = json.loads((run/"complete.json").read_text())
        df = pd.read_csv(run/"per_study.csv")
        if (receipt.get("seed", receipt.get("split_seed")) != seed or
                df[["study", "method"]].duplicated().any() or
                not (df.groupby("method").n.sum() == receipt["specimens"]).all() or
                not (df.groupby("method").size() == receipt["studies"]).all()):
            raise ValueError(f"Inconsistent completed run {run}")
        dfs.append(df.assign(seed=seed))
    full = pd.concat(dfs, ignore_index=True)
    metrics = full.columns.difference(["study", "seed", "method", "n", "excluded"])
    if not full.groupby(["method","study"]).size().eq(5).all():
        raise ValueError("Expected identical study set per model and split")
    by_study = full.groupby(["method", "study"])[metrics].mean()
    by_study.groupby(level="method").mean().to_csv(path/"five_seed_means.csv")
    if "study_dirichlet_moments" in by_study.index.get_level_values("method"):
        pairs = [*pairs, ("ltn_integrated","study_dirichlet_moments"),
                 ("dtm_conjugate","study_dirichlet_moments")]
    rows = []
    for a, b in pairs:
        delta = by_study.xs(a)-by_study.xs(b)
        if delta.isna().any().any():
            raise ValueError("Cannot pair studies")
        # Studies are the resampling units. Each unit carries its five splits together.
        rng = np.random.default_rng(20261122)
        idx = rng.integers(len(delta), size=(5000, len(delta)))
        for metric in metrics:
            d = delta[metric].to_numpy()
            low, high = np.quantile(d[idx].mean(1), [.025,.975])
            rows.append(dict(first=a, second=b, metric=metric, first_minus_second=d.mean(),
                             study_boot_low=low, study_boot_high=high,
                             first_lower_studies=int((d < 0).sum()), n_studies=len(d)))
    pd.DataFrame(rows).to_csv(path/"paired_study_contrasts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--mode", choices=["reads", "branch"], required=True)
    args = parser.parse_args()
    if args.mode == "reads":
        pairs = [("dtm_updated", "dtm_fresh"), ("ltn_updated", "ltn_fresh"),
                 ("dtm_updated", "ltn_updated"), ("dtm_updated", "smoothed_specimen")]
    else:
        pairs = [("ltn_integrated","ltn_amortized"), ("ltn_integrated","dtm_conjugate"),
                 ("ltn_integrated","dirichlet_total_one"), ("dirichlet_total_one","dtm_conjugate"),
                 ("ltn_integrated","dirichlet_jeffreys")]
    aggregate(args.path, pairs)

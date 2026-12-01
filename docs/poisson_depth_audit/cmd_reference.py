"""Metadata-only reference rates for cMD's held-out Npoisrate experiments.

Run with a Python environment containing pandas, NumPy, and PyTorch:
  python docs/poisson_depth_audit/cmd_reference.py

These are *not* checkpoint values.  The abundance table needed for the
min_richness / selected-taxon filters is unavailable locally, and fitted
depth_log_lambda parameters were not saved in the synced run directories.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dataset import _one_per_subject, cohort_filter_mask  # noqa: E402

OUT = Path(__file__).resolve().parent
COHORTS = ("combined4", "combined10", "healthy_nonnewborn", "disease_nonnewborn")
CONFIG_DIR = ROOT / "configs/treevae/holdout/cmd"
RAW_METADATA = ROOT / "curatedMetagenomicData_output/sample_metadata.parquet"


def config_for(cohort: str, seed: int) -> dict:
    hits = list(CONFIG_DIR.glob(
        f"s{seed}__sec331_100k_rootdepth__{cohort}_ltn_glasso1_uzmhattn_Npoisrate.json"
    ))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one LTN config for {cohort}, seed {seed}: {hits}")
    return json.loads(hits[0].read_text())


def metadata_only_cohort(source: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Reproduce filters not requiring the unavailable abundance matrix."""
    assert cfg.get("batch_presence_order") == "before_prevalence"
    md = source.set_index("sample_id")
    if cfg.get("body_site"):
        md = md.loc[md["body_site"] == cfg["body_site"]]
    if cfg.get("one_per_subject") and cfg.get("dedup_before_cohort_filter"):
        md, _ = _one_per_subject(
            md, md[["number_reads"]], cfg["subject_col"], cfg["dedup_seed"]
        )
    if cfg.get("min_real_depth", 0) > 0:
        md = md.loc[md["number_reads"] >= cfg["min_real_depth"]]
    if cfg.get("include_studies"):
        md = md.loc[md["study_name"].isin(cfg["include_studies"])]
    if cfg.get("exclude_studies"):
        md = md.loc[~md["study_name"].isin(cfg["exclude_studies"])]
    if cfg.get("min_disease_samples", 0) > 0:
        label = md[cfg.get("label_col", "disease")].fillna("unknown").astype(str)
        counts = label.value_counts()
        md = md.loc[label.isin(counts[counts >= cfg["min_disease_samples"]].index)]
    has_cohort_filter = bool(cfg.get("row_filter_vals") or cfg.get("row_filter_diseases")
                             or cfg.get("batch_presence_filters")
                             or cfg.get("batch_presence_min_n"))
    if has_cohort_filter:
        keep = cohort_filter_mask(
            md, cfg.get("batch_col", "study_name"), cfg.get("label_col", "disease"),
            cfg.get("row_filter_col"), cfg.get("row_filter_vals"),
            cfg.get("row_filter_diseases"), cfg.get("batch_presence_filters"),
            cfg.get("batch_presence_combine", "AND"),
            cfg.get("batch_presence_min_n", 0),
            cfg.get("batch_presence_min_n_scope", "all"),
        )
        md = md.loc[keep]
    if cfg.get("one_per_subject") and not cfg.get("dedup_before_cohort_filter"):
        md, _ = _one_per_subject(
            md, md[["number_reads"]], cfg["subject_col"], cfg["dedup_seed"]
        )
    if cfg.get("min_study_participants", 0) > 0:
        grouped = md.groupby("study_name")
        size = grouped.size()
        participants = grouped["subject_id"].nunique().where(lambda n: n > 0, size)
        md = md.loc[md["study_name"].isin(
            participants[participants >= cfg["min_study_participants"]].index
        )]
    if cfg.get("min_study_samples", 0) > 0:
        counts = md["study_name"].value_counts()
        md = md.loc[md["study_name"].isin(
            counts[counts >= cfg["min_study_samples"]].index
        )]
    return md


def observed_sizes(cfg: dict, cohort: str) -> tuple[dict[str, int], dict[str, int]]:
    # Historical whole-cohort Npoisrate scoring saved study names and full N.
    old_path = (ROOT / "outputs/sec331_rootdepth" / cohort /
                f"{cohort}_ltn_glasso1_uzmhattn_Npoisrate/metrics_per_batch.csv")
    old = pd.read_csv(old_path)
    assert old["batch_label"].is_unique
    full = dict(zip(old["batch_label"], old["n_real_total"].astype(int)))

    # Active held-out covariance scorer records uncapped test N under mode=prior.
    current_path = ROOT / cfg["out_dir"] / "metrics_cov_per_batch_test.csv"
    test = pd.read_csv(current_path).query("mode == 'prior'").sort_values("batch")
    labels = sorted(full)
    assert len(test) == len(labels) and test["batch"].tolist() == list(range(len(labels)))
    return full, dict(zip(labels, test["n_real"].astype(int)))


def heldout_split(md: pd.DataFrame, seed: int, frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Match treevae.holdout.split_indices for the metadata-only rows."""
    labels = sorted(md["study_name"].unique())
    b = pd.Categorical(md["study_name"], categories=labels).codes
    ids = md.index.astype(str).to_numpy()
    test = []
    for lvl in np.unique(b):
        rows = np.flatnonzero(b == lvl)
        rows = rows[np.argsort(ids[rows], kind="stable")]
        n_test = min(int(np.floor(frac * len(rows) + 0.5)), len(rows) - 1)
        rng = np.random.default_rng([int(seed), int(lvl)])
        test.append(rows[rng.permutation(len(rows))[:n_test]])
    te = np.sort(np.concatenate(test))
    tr = np.setdiff1d(np.arange(len(md)), te)
    return tr, te


def depth_n(md: pd.DataFrame, cfg: dict) -> np.ndarray:
    # treevae.data casts number_reads to float32; treevae.tree.rarefy_depth
    # then multiplies in float64, floors, and enforces min_rarefied_depth.
    raw = md["number_reads"].to_numpy(dtype=np.float32)
    frac = float(cfg.get("rarefy_frac", 1.0))
    if frac == 1.0:
        return raw.astype(np.float64)
    return np.maximum(np.floor(raw.astype(np.float64) * frac),
                      float(cfg.get("min_rarefied_depth", 10)))


def main() -> None:
    source = pd.read_parquet(RAW_METADATA)
    rows = []
    for cohort in COHORTS:
        cfg0 = config_for(cohort, 0)
        md = metadata_only_cohort(source, cfg0)
        actual_full, _ = observed_sizes(cfg0, cohort)
        # A few study levels present in metadata vanish after abundance QC.
        md = md.loc[md["study_name"].isin(actual_full)]
        for seed in range(5):
            cfg = config_for(cohort, seed)
            assert cfg["rarefy_frac"] == 0.001
            full, actual_test = observed_sizes(cfg, cohort)
            tr, te = heldout_split(md, cfg["holdout"]["seed"],
                                   cfg["holdout"]["test_frac"])
            # random_split uses randperm on the outer-training dataset.
            n_val = int(len(tr) * cfg["val_frac"])
            g = torch.Generator().manual_seed(int(cfg["train_seed"]))
            perm = torch.randperm(len(tr), generator=g).numpy()
            inner = tr[perm[:len(tr) - n_val]]
            depth = depth_n(md, cfg)
            study = md["study_name"].to_numpy()
            for name in sorted(full):
                all_rows = np.flatnonzero(study == name)
                outer_rows = tr[study[tr] == name]
                inner_rows = inner[study[inner] == name]
                metadata_test = int((study[te] == name).sum())
                rows.append(dict(
                    cohort=cohort, seed=seed, study=name,
                    n_actual_full=int(full[name]),
                    n_metadata_candidates=len(all_rows),
                    n_unresolved_exclusions=len(all_rows) - int(full[name]),
                    n_actual_test=int(actual_test[name]),
                    n_metadata_test=metadata_test,
                    outer_rate_status=(
                        "cohort_matched_reconstruction"
                        if len(all_rows) == int(full[name])
                        and metadata_test == int(actual_test[name])
                        else "approximate_missing_abundance_rows"
                    ),
                    n_metadata_outer_train=len(outer_rows),
                    n_metadata_inner_train=len(inner_rows),
                    reference_lambda_outer=float(depth[outer_rows].mean()),
                    reference_lambda_inner=float(depth[inner_rows].mean()),
                    reference_sd_outer=float(depth[outer_rows].std(ddof=1)),
                    poisson_sd_at_outer_lambda=float(np.sqrt(depth[outer_rows].mean())),
                    reference_variance_to_mean_outer=float(
                        depth[outer_rows].var(ddof=1) / depth[outer_rows].mean()),
                    reference_raw_mean_full=float(
                        md["number_reads"].to_numpy()[all_rows].mean()),
                ))
    frame = pd.DataFrame(rows)
    path = OUT / "cmd_poisson_depth_reference.csv"
    frame.to_csv(path, index=False, float_format="%.3f")
    print(f"Wrote {len(frame)} rows to {path}")
    print(frame.query("seed == 0").groupby("cohort")[[
        "n_actual_full", "n_metadata_candidates", "n_actual_test", "n_metadata_test"
    ]].sum().to_string())


if __name__ == "__main__":
    main()

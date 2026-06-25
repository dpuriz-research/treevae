"""
dataset.py — Dataset class and end-to-end data loading for MrVI models.

load_and_preprocess()  loads curatedMetagenomicData output, applies the
stool body-site filter, selects taxa (top-N by prevalence + random-N),
re-normalises, and encodes all covariates.  Returns a single dict that
all three model training scripts consume identically.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class MetagenomicDataset(Dataset):
    """
    One row = one sample.

    x_n    : relative abundance over selected taxa   (G,)
    s_n    : disease label index   — counterfactual axis
    b_n    : study_name index      — nuisance batch
    subj_n : subject_id index      — longitudinal grouping for MoG prior
    """
    def __init__(self, abundance: np.ndarray, s_n: np.ndarray, b_n: np.ndarray,
                 subj_n: np.ndarray):
        row_sums = abundance.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        self.X      = torch.tensor(abundance / row_sums, dtype=torch.float32)
        self.s_n    = torch.tensor(s_n,    dtype=torch.long)
        self.b_n    = torch.tensor(b_n,    dtype=torch.long)
        self.subj_n = torch.tensor(subj_n, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (self.X[idx], self.s_n[idx], self.b_n[idx], self.subj_n[idx])


class AgeMetagenomicDataset(MetagenomicDataset):
    """MetagenomicDataset extended with age_cat_n (5-tuple per sample)."""
    def __init__(self, abundance: np.ndarray, s_n: np.ndarray, b_n: np.ndarray,
                 subj_n: np.ndarray, age_cat_n: np.ndarray):
        super().__init__(abundance, s_n, b_n, subj_n)
        self.age_cat_n = torch.tensor(age_cat_n, dtype=torch.long)

    def __getitem__(self, idx):
        return (self.X[idx], self.s_n[idx], self.b_n[idx],
                self.subj_n[idx], self.age_cat_n[idx])


def load_and_preprocess(
    data_dir:             Path,
    top_n:                int        = 90,
    rand_n:               int        = 10,
    body_site:            str        = "stool",
    seed:                 int        = 42,
    taxa_override:        list       = None,
    taxa_universe:        list       = None,
    min_prevalence:       float      = 0.0,
    min_study_samples:    int        = 0,
    min_study_participants: int      = 0,
    min_disease_samples:  int        = 0,
    exclude_studies:      list       = None,
    include_studies:      list       = None,
    label_col:            str        = "disease",
    batch_col                        = "study_name",
) -> dict:
    """
    Load and preprocess curatedMetagenomicData output.

    Parameters
    ----------
    data_dir      : directory containing relative_abundance.parquet and
                    sample_metadata.parquet
    top_n         : number of most-prevalent taxa to keep
    rand_n        : number of additional taxa sampled at random from the rest
    body_site     : body-site filter (None to skip)
    seed          : RNG seed for random taxon selection
    taxa_universe : optional allowlist — top_n/random selection is restricted
                    to these taxa (e.g. taxa present in a phylogenetic tree)

    Returns
    -------
    dict with keys
        X, s_n, b_n, subj_n  — numpy arrays (N, ...)
        taxa_info   — DataFrame with taxon / selection / prevalence columns
        taxa        — list of selected taxon names (length top_n + rand_n)
        abundance   — normalised DataFrame over selected taxa
        metadata    — sample metadata DataFrame (filtered, index = sample_id)
        n_samples, n_batches  — cardinalities for embedding layers
    """
    data_dir = Path(data_dir)
    abundance = pd.read_parquet(data_dir / "relative_abundance.parquet")
    metadata  = pd.read_parquet(data_dir / "sample_metadata.parquet")

    abundance = abundance.set_index("sample_id")
    metadata  = metadata.set_index("sample_id")
    abundance = abundance.loc[metadata.index]

    if body_site and "body_site" in metadata.columns:
        mask      = metadata["body_site"] == body_site
        metadata  = metadata[mask]
        abundance = abundance.loc[metadata.index]
        print(f"Retained {len(metadata)} {body_site} samples.")

    # ── Explicit study inclusion allowlist (applied first) ─────────────────────
    if include_studies:
        incl      = set(include_studies)
        keep      = metadata["study_name"].isin(incl)
        present   = sorted(incl & set(metadata["study_name"].unique()))
        missing   = sorted(incl - set(metadata["study_name"].unique()))
        metadata  = metadata[keep]
        abundance = abundance.loc[metadata.index]
        print(f"Restricted to {len(present)} studies ({len(metadata)} samples): {present}")
        if missing:
            print(f"  (requested but absent: {missing})")

    # ── Explicit study exclusion (applied to BOTH train and eval) ──────────────
    if exclude_studies:
        excl      = set(exclude_studies)
        keep      = ~metadata["study_name"].isin(excl)
        n_drop    = int((~keep).sum())
        present   = sorted(excl & set(metadata["study_name"].unique()))
        metadata  = metadata[keep]
        abundance = abundance.loc[metadata.index]
        print(f"Excluded {n_drop} samples from {len(present)} studies: {present}")

    # ── Drop studies with too few PARTICIPANTS (unique subject_id) ─────────────
    if min_study_participants > 0 and "study_name" in metadata.columns:
        grp   = metadata.groupby("study_name")
        nuniq = grp["subject_id"].nunique() if "subject_id" in metadata.columns else grp.size()
        size  = grp.size()
        part  = nuniq.where(nuniq > 0, size)          # fall back to #samples if subj missing
        small = part[part < min_study_participants].index
        keep  = ~metadata["study_name"].isin(small)
        n_drop = int((~keep).sum())
        if n_drop > 0:
            print(f"Dropped {n_drop} samples from {len(small)} studies with "
                  f"< {min_study_participants} participants.")
        metadata  = metadata[keep]
        abundance = abundance.loc[metadata.index]

    # ── Study / disease inclusion thresholds ──────────────────────────────
    if min_study_samples > 0:
        counts = metadata["study_name"].value_counts()
        keep   = metadata["study_name"].isin(counts[counts >= min_study_samples].index)
        n_drop = (~keep).sum()
        if n_drop > 0:
            print(f"Dropped {n_drop} samples from {(~keep).groupby(metadata['study_name']).any().sum()} "
                  f"studies with < {min_study_samples} observations.")
        metadata  = metadata[keep]
        abundance = abundance.loc[metadata.index]

    if min_disease_samples > 0:
        label_vals = metadata[label_col].fillna("unknown").astype(str)
        counts     = label_vals.value_counts()
        keep       = label_vals.isin(counts[counts >= min_disease_samples].index)
        n_drop     = (~keep).sum()
        if n_drop > 0:
            print(f"Dropped {n_drop} samples from {(~keep).groupby(label_vals).any().sum()} "
                  f"{label_col} groups with < {min_disease_samples} observations.")
        metadata  = metadata[keep]
        abundance = abundance.loc[metadata.index]

    # Normalise over all taxa first (for stable prevalence computation)
    abundance = abundance.div(abundance.sum(axis=1), axis=0).fillna(0)

    # ── Taxa selection ────────────────────────────────────────────────────
    prevalence = (abundance > 0).mean(axis=0)

    if taxa_override is not None:
        # Use exact pre-saved taxa list (for inference / comparison scripts)
        selected_taxa = [t for t in taxa_override if t in abundance.columns]
        taxa_info = pd.DataFrame({
            "taxon":     selected_taxa,
            "prevalence": prevalence.reindex(selected_taxa).values,
        })
    else:
        if taxa_universe is not None:
            universe_set   = set(taxa_universe)
            candidate_prev = prevalence.loc[prevalence.index.intersection(universe_set)]
        else:
            candidate_prev = prevalence

        if min_prevalence > 0.0:
            candidate_prev = candidate_prev[candidate_prev >= min_prevalence]

        if top_n is None:
            # Use all qualifying taxa, sorted by descending prevalence
            selected_taxa = candidate_prev.sort_values(ascending=False).index.tolist()
            taxa_info = pd.DataFrame({
                "taxon":      selected_taxa,
                "selection":  ["all"] * len(selected_taxa),
                "prevalence": prevalence[selected_taxa].values,
            })
        else:
            top_taxa      = candidate_prev.nlargest(top_n).index.tolist()
            rest_taxa     = [c for c in candidate_prev.index if c not in set(top_taxa)]
            rng           = np.random.default_rng(seed)
            rand_taxa     = rng.choice(rest_taxa, size=min(rand_n, len(rest_taxa)),
                                       replace=False).tolist()
            selected_taxa = top_taxa + rand_taxa
            taxa_info = pd.DataFrame({
                "taxon":     selected_taxa,
                "selection": (["top_prevalence"] * len(top_taxa) +
                              ["random"]         * len(rand_taxa)),
                "prevalence": prevalence[selected_taxa].values,
            })

    abundance = abundance[selected_taxa]

    # Drop samples with no signal in the selected taxa
    row_sums  = abundance.sum(axis=1)
    n_dropped = (row_sums == 0).sum()
    if n_dropped > 0:
        print(f"Dropping {n_dropped} samples with no detected taxa in selected set.")
        keep      = row_sums > 0
        abundance = abundance[keep]
        metadata  = metadata.loc[abundance.index]

    # Re-normalise over selected taxa only
    abundance = abundance.div(abundance.sum(axis=1), axis=0).fillna(0)
    G = abundance.shape[1]
    if taxa_override is not None:
        print(f"Taxa selected: {G} (from saved taxa_override list)")
    elif top_n is None:
        prev_str = f", prev≥{min_prevalence:.2f}" if min_prevalence > 0 else ""
        print(f"Taxa selected: {G} (all{prev_str})")
    else:
        print(f"Taxa selected: {G} ({len(top_taxa)} top-prevalence + {len(rand_taxa)} random)")

    # ── Covariates ────────────────────────────────────────────────────────
    metadata = metadata.copy()

    # s_n — label for counterfactual axis (default: disease, configurable via label_col).
    # label_col None / "none" / "(unconditional)" (or an absent column) => a single
    # label level, so the u->z module is the identity and generation is unconditional
    # on s_n (the disease/target covariate is switched off).
    if label_col in (None, "none", "None", "", "(none)", "(unconditional)"):
        metadata["sample_label"] = "__all__"
    elif label_col not in metadata.columns:
        print(f"label_col {label_col!r} not in metadata — generating unconditionally "
              "(single label level, u->z module is identity)")
        metadata["sample_label"] = "__all__"
    else:
        metadata["sample_label"] = metadata[label_col].fillna("unknown").astype(str)
    metadata["sample_idx"]   = pd.Categorical(metadata["sample_label"]).codes

    # b_n — the FiLM conditioning covariate (MrVI's target covariate s_n).
    # Configurable via batch_col: a single metadata column (default 'study_name')
    # or a list of columns to concatenate (MrVI-style combined covariate).
    cols = [batch_col] if isinstance(batch_col, str) else list(batch_col)
    missing_cols = [c for c in cols if c not in metadata.columns]
    if missing_cols:
        print(f"batch_col {missing_cols} not in metadata — falling back to 'study_name'")
        cols = ["study_name"]
    batch_series = metadata[cols[0]].fillna("unknown").astype(str)
    for c in cols[1:]:
        batch_series = batch_series + "|" + metadata[c].fillna("unknown").astype(str)
    metadata["batch_label"] = batch_series
    metadata["batch_idx"]   = pd.Categorical(metadata["batch_label"]).codes
    print(f"Conditioning covariate (s_n) = {cols}: "
          f"{metadata['batch_idx'].nunique()} levels")

    # subj_n — subject_id (longitudinal grouping; no embedding, used in MoG KL)
    subj_filled = metadata["subject_id"].astype(str).copy()
    missing_mask = metadata["subject_id"].isna()
    subj_filled[missing_mask] = "__indep_" + metadata.index[missing_mask].astype(str)
    metadata["subject_idx"] = pd.Categorical(subj_filled).codes

    # age_cat_n — age category (optional conditioning variable)
    age_cats = metadata["age_category"].fillna("unknown").astype(str)
    metadata["age_cat_label"] = age_cats
    metadata["age_cat_idx"]   = pd.Categorical(age_cats).codes

    n_samples   = int(metadata["sample_idx"].nunique())
    n_batches   = int(metadata["batch_idx"].nunique())
    n_age_cats  = int(metadata["age_cat_idx"].nunique())

    print(f"Observations (N):           {len(abundance)}")
    print(f"Taxa (G):                   {G}")
    print(f"Disease groups (K_s):       {n_samples}")
    print(f"Study batches  (K_b):       {n_batches}")
    print(f"Age categories (K_a):       {n_age_cats}")

    return dict(
        X          = abundance.values.astype(np.float32),
        s_n        = metadata["sample_idx"].values.astype(np.int64),
        b_n        = metadata["batch_idx"].values.astype(np.int64),
        subj_n     = metadata["subject_idx"].values.astype(np.int64),
        age_cat_n  = metadata["age_cat_idx"].values.astype(np.int64),
        taxa_info  = taxa_info,
        taxa       = selected_taxa,
        abundance  = abundance,
        metadata   = metadata,
        n_samples  = n_samples,
        n_batches  = n_batches,
        n_age_cats = n_age_cats,
    )

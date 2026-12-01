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


def batch_presence_mask(metadata: pd.DataFrame, batch_col, filters: list,
                        combine: str = "AND", min_n: int = 0) -> pd.Series:
    """Boolean row mask: keep every row whose batch passes the batch-presence
    filters (a batch is kept if ANY of its rows match a filter's values,
    combined AND/OR across filters — batches, not individual rows, are what's
    included/excluded) AND has >= ``min_n`` rows total. A filter value is
    matched against multi-label columns (e.g. ``disease`` = ``"IBD;something"``)
    by splitting on ``;`` — a row matches if ANY of its own labels is in the
    filter's value set. Mirrors dashboard/lib's batch_level_mask exactly so a
    filter downloaded from the dashboard (Data / Alpha / Sparsity / C2ST
    "Filters" panel) selects the identical cohort here at train time."""
    cols = [batch_col] if isinstance(batch_col, str) else list(batch_col)
    bcol = metadata[cols[0]].fillna("unknown").astype(str)
    for c in cols[1:]:
        bcol = bcol + "|" + metadata[c].fillna("unknown").astype(str)
    keep = pd.Series(True, index=metadata.index)
    if min_n and min_n > 0:
        counts = bcol.value_counts()
        eligible = set(counts[counts >= min_n].index)
        keep &= bcol.isin(eligible)
    active = [f for f in (filters or []) if f.get("col") and f.get("vals")]
    if not active:
        return keep
    per_filter = []
    for f in active:
        col, vals = f["col"], set(f["vals"])
        if col not in metadata.columns:
            per_filter.append(pd.Series(False, index=metadata.index))
            continue
        raw = metadata[col].fillna("unknown").astype(str)
        hit = raw.apply(lambda v: bool(set(v.split(";")) & vals))
        eligible_batches = set(bcol[hit].unique())
        per_filter.append(bcol.isin(eligible_batches))
    combined = pd.concat(per_filter, axis=1)
    combo = combined.all(axis=1) if combine == "AND" else combined.any(axis=1)
    return keep & combo


def cohort_filter_mask(metadata: pd.DataFrame, batch_col, label_col: str,
                       row_filter_col: str = None, row_filter_vals: list = None,
                       row_filter_diseases: list = None,
                       batch_presence_filters: list = None,
                       batch_presence_combine: str = "AND",
                       batch_presence_min_n: int = 0,
                       batch_presence_min_n_scope: str = "all") -> pd.Series:
    """Row-level + batch-presence cohort filter, mirroring the dashboard's
    ``filter_controls``/``_beta_real`` "keep" mask exactly (row filter column/
    values + disease one-hot OR + batch-presence — everything EXCEPT the
    richness range, which is computed on the post-taxa-selection data and
    isn't available at this stage of the pipeline; every filter JSON the
    dashboard has actually exported so far leaves richness at its full
    observed range, i.e. a no-op, so this is not a meaningful gap in practice).
    A filter downloaded from Data / Alpha / Sparsity / C2ST / Beta
    diversity's "Filters" panel reproduces the identical cohort here at train
    time as it showed on that page."""
    keep = pd.Series(True, index=metadata.index)
    if row_filter_col and row_filter_col != "(none)" and row_filter_vals:
        keep &= metadata[row_filter_col].astype("string").fillna("NA").isin(
            set(row_filter_vals))
    if row_filter_diseases:
        # Disease filtering is independent of label_col (mirrors the dashboard's
        # own disease_col convention, dashboard/app.py: "disease" if present,
        # regardless of which covariate the model is being conditioned on) --
        # NOT tied to label_col, so this filter still restricts to the intended
        # disease cohort even when label_col is switched to e.g. "age_category".
        vals = set(row_filter_diseases)
        disease_col = "disease" if "disease" in metadata.columns else label_col
        raw = metadata[disease_col].fillna("unknown").astype(str)
        keep &= raw.apply(lambda v: bool(set(v.split(";")) & vals))
    if batch_presence_filters or batch_presence_min_n:
        if batch_presence_min_n_scope == "filtered":
            bkeep = batch_presence_mask(metadata[keep], batch_col,
                                        batch_presence_filters,
                                        batch_presence_combine,
                                        batch_presence_min_n)
            keep &= bkeep.reindex(metadata.index, fill_value=False)
        else:
            keep &= batch_presence_mask(metadata, batch_col, batch_presence_filters,
                                        batch_presence_combine, batch_presence_min_n)
    return keep


def _one_per_subject(metadata: pd.DataFrame, abundance: pd.DataFrame,
                     subject_col: str, dedup_seed: int,
                     order_col: str = "days_from_first_collection"):
    """One-row-per-subject de-duplication, CHRONOLOGICALLY FIRST where possible.

    Longitudinal cohorts violate the i.i.d. assumption every model here makes, so
    the cohort is thinned to one observation per subject.  WHICH observation is a
    modelling choice, not a detail:

      * A seeded RANDOM pick (the previous behaviour) samples a subject at an
        arbitrary point in their trajectory.  Across subjects that mixes early and
        late timepoints, which inflates within-cohort variance for any cohort with
        real temporal structure -- infant development, post-treatment recovery,
        disease progression -- and does so unevenly across studies depending on
        their sampling schedules.
      * The chronologically FIRST sample is a consistent, interpretable anchor:
        every subject enters at their own baseline.  It is also the convention
        that makes a cross-sectional read of a longitudinal cohort defensible.

    ``order_col`` (cMD's ``days_from_first_collection``) supplies the ordering.
    Coverage is not universal -- measured on the disease_nonnewborn cohort, 1062
    of 1136 multi-sample subjects (93.5%) carry it on every row; the 74 that do
    not are concentrated in HMP_2012.  Those subjects fall back to the SEEDED
    RANDOM pick, so the result stays deterministic and no subject is dropped for
    want of a date.  Ties (same day) break on first occurrence, which is stable
    because the caller's frame is in file order.

    Missing subject ids are treated as singleton sample ids, so de-duplication
    never silently drops samples only because the subject column is sparse.
    """
    if subject_col not in metadata.columns or not metadata[subject_col].notna().any():
        print(f"one_per_subject requested but no usable '{subject_col}' column — "
              "keeping full cohort (e.g. HMC has no per-sample subject id).")
        return metadata, abundance
    n0 = len(metadata)
    subj = metadata[subject_col].astype("string")
    subj = subj.where(subj.notna(), metadata.index.to_series().astype("string"))
    work = metadata.assign(_subj=subj.values)

    have_order = (order_col in metadata.columns
                  and metadata[order_col].notna().any())
    if not have_order:
        kept_idx = work.groupby("_subj", sort=False).sample(
            n=1, random_state=dedup_seed).index
        print(f"one_per_subject: no usable '{order_col}' — seeded random pick. "
              f"{n0} → {len(kept_idx)} samples.")
    else:
        # subjects whose rows ALL lack a date can't be ordered -> random fallback
        dated = work[order_col].notna()
        any_date = dated.groupby(work["_subj"]).transform("any")
        chrono_part = work[any_date]
        random_part = work[~any_date]

        # NaN dates within an otherwise-dated subject sort last, never first
        chrono_idx = (chrono_part.sort_values(order_col, kind="mergesort",
                                              na_position="last")
                                 .groupby("_subj", sort=False)
                                 .head(1).index)
        random_idx = (random_part.groupby("_subj", sort=False)
                                 .sample(n=1, random_state=dedup_seed).index
                      if len(random_part) else metadata.index[:0])
        kept_idx = metadata.index[metadata.index.isin(
            chrono_idx.union(random_idx))]        # restore original row order
        # Only MULTI-sample subjects represent an actual choice; singletons are
        # kept whichever branch they land in, so counting them as "random
        # fallback" wildly overstates how much is left to chance.
        nper = work.groupby("_subj", sort=False).size()
        contested = set(nper[nper > 1].index)
        c_ch = int(chrono_part.loc[chrono_idx, "_subj"].isin(contested).sum())
        c_rd = (int(random_part.loc[random_idx, "_subj"].isin(contested).sum())
                if len(random_idx) else 0)
        print(f"one_per_subject: {n0} → {len(kept_idx)} samples. "
              f"Of {len(contested)} multi-sample subjects, {c_ch} resolved "
              f"chronologically via '{order_col}' and {c_rd} by seeded random "
              f"(no date on any row); the rest were singletons.")

    metadata = metadata.loc[kept_idx]
    abundance = abundance.loc[metadata.index]
    print(f"  → {metadata[subject_col].nunique()} unique non-missing subjects.")
    return metadata, abundance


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
    min_real_depth:       int        = 0,
    min_richness:         int        = 0,
    exclude_studies:      list       = None,
    include_studies:      list       = None,
    label_col:            str        = "disease",
    batch_col                        = "study_name",
    batch_presence_filters: list     = None,
    batch_presence_combine: str      = "AND",
    batch_presence_min_n: int        = 0,
    batch_presence_min_n_scope: str  = "all",
    batch_presence_order: str        = "after_prevalence",
    row_filter_col:       str        = None,
    row_filter_vals:      list       = None,
    row_filter_diseases:  list       = None,
    one_per_subject:      bool       = False,
    subject_col:          str        = "subject_id",
    dedup_seed:           int        = 0,
    dedup_before_cohort_filter: bool = True,
    include_samples:      list       = None,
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
    batch_presence_filters : list[{"col": str, "vals": [...]}] — keep only
                    batches (grouped by ``batch_col``) with >= 1 row matching
                    EACH filter's values (multi-label columns split on ``;``);
                    combined AND/OR across filters via ``batch_presence_combine``.
                    Matches dashboard/lib's batch_level_mask + the "Download
                    filter JSON" format exactly, so a filter exported from the
                    dashboard reproduces the same cohort at train time.
    batch_presence_min_n : drop batches with fewer than this many total rows
                    (unconditional AND, same semantics as the dashboard).
    batch_presence_min_n_scope : "all" (default) counts all rows in a batch;
                    "filtered" counts only rows surviving row_filter_col/
                    row_filter_vals and row_filter_diseases first. Use
                    "filtered" for cohorts like "healthy-only batches with
                    >=50 healthy samples".
    batch_presence_order : "before_prevalence" — apply the batch-presence
                    filter first, so taxa prevalence/selection is computed
                    ONLY on the filtered cohort (a narrower, disease-cohort-
                    specific taxa set); "after_prevalence" (default) —
                    compute prevalence/taxa selection on the FULL retained
                    cohort first, then subset samples to the filtered batches
                    (taxa set matches the unfiltered run; only N shrinks).
    row_filter_col/row_filter_vals : keep only rows whose ``row_filter_col``
                    value is in ``row_filter_vals`` (e.g. age_category in
                    ["adult","child","schoolage","senior"] excludes "newborn").
                    Applied at the same pipeline stage as the batch-presence
                    filter (governed by the same ``batch_presence_order``).
    row_filter_diseases : keep only rows whose ``label_col`` value (multi-label,
                    split on ``;``) intersects this list — the dashboard's
                    "Diseases — one-hot OR" control. Same stage/order as above.
    one_per_subject : keep a single seeded random observation per subject_id.
                    By default this happens after cohort-defining row/batch
                    filters and before prevalence. Set
                    ``dedup_before_cohort_filter=True`` for sensitivity runs
                    where the same row/batch/prevalence filters should be
                    reapplied after longitudinal de-duplication.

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

    # Optional explicit sample list (e.g. only samples in which a chosen set of
    # taxa is present), applied before every other filter; None = no-op.
    if include_samples is not None:
        wanted = set(map(str, include_samples))
        metadata  = metadata[metadata.index.astype(str).isin(wanted)]
        abundance = abundance.loc[metadata.index]
        print(f"include_samples: kept {len(metadata)} of {len(wanted)} listed samples.")

    # ── One observation per donor: the CHRONOLOGICALLY FIRST ──────────────────
    # Runs here, immediately after the body-site filter and BEFORE per-sample QC
    # and every cohort-defining filter, mirroring the documented pipeline order
    # (stool -> dedup -> QC -> cohort filter -> study floor -> prevalence).
    #
    # TWO CONSEQUENCES OF THIS PLACEMENT, both deliberate:
    #  * "first" is the donor's first STOOL sample, not their first sample within
    #    the cohort being built. A donor whose earliest sample falls outside the
    #    cohort (e.g. a newborn row in a non-newborn cohort) is therefore dropped
    #    entirely rather than represented by a later, eligible sample.
    #  * a donor whose first sample fails QC is lost, with no fallback to their
    #    next sample.
    # Set ``dedup_before_cohort_filter=False`` for the older behaviour, which
    # deduplicated within the already-filtered cohort and so lost a donor only
    # when none of their samples qualified.
    did_dedup = False
    if one_per_subject and dedup_before_cohort_filter:
        metadata, abundance = _one_per_subject(
            metadata, abundance, subject_col, dedup_seed)
        did_dedup = True

    # ── Per-sample QC: sequencing depth and observed richness ─────────────────
    # ``min_real_depth`` is gated on count_depth="n_reads" by the caller (a fixed
    # count depth ignores the real one, so the floor would filter on a quantity
    # the model never sees). ``min_richness`` counts detected taxa over ALL
    # abundance columns -- the sample's observed richness, not richness within
    # the K taxa selected later, which do not exist yet at this point. Same
    # definition HMC's own min_richness uses.
    if min_real_depth > 0 and "number_reads" in metadata.columns:
        keep = metadata["number_reads"] >= min_real_depth
        n_drop = int((~keep).sum())
        if n_drop > 0:
            print(f"Dropped {n_drop} samples with real sequencing depth "
                  f"< {min_real_depth} reads (count_depth='n_reads' QC floor).")
        metadata  = metadata[keep]
        abundance = abundance.loc[metadata.index]

    if min_richness > 0:
        keep = (abundance > 0).sum(axis=1) >= min_richness
        n_drop = int((~keep).sum())
        if n_drop > 0:
            print(f"Dropped {n_drop} samples with fewer than {min_richness} "
                  f"detected taxa (richness QC floor).")
        abundance = abundance[keep]
        metadata  = metadata.loc[abundance.index]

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

    # NB: the STUDY-SIZE thresholds (min_study_participants / min_study_samples)
    # used to run here, i.e. BEFORE the cohort filter. They now run after it and
    # after de-duplication -- see "Study-size thresholds" below for why.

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

    # ── Cohort filter (row + batch-presence), BEFORE prevalence (taxa
    # selection sees only the filtered cohort) ──────────────────────────────
    if batch_presence_order == "before_prevalence" and (
            batch_presence_filters or batch_presence_min_n
            or row_filter_vals or row_filter_diseases):
        keep = cohort_filter_mask(metadata, batch_col, label_col,
                                  row_filter_col, row_filter_vals,
                                  row_filter_diseases, batch_presence_filters,
                                  batch_presence_combine, batch_presence_min_n,
                                  batch_presence_min_n_scope)
        n_drop = int((~keep).sum())
        if n_drop > 0:
            print(f"cohort filter (before prevalence): kept "
                  f"{int(keep.sum())}, dropped {n_drop} samples.")
        metadata  = metadata[keep]
        abundance = abundance.loc[metadata.index]

    # ── One sample per subject (longitudinal / non-iid handling) ───────────────
    # Applied AFTER the cohort-defining filters and BEFORE prevalence, so taxa
    # prevalence/selection — and everything downstream — is computed on i.i.d. data
    # (one obs per subject within the modelled cohort). Seeded/reproducible. No-op
    # when the subject column is absent (e.g. HMC). Samples with a missing subject
    # id are each kept as their own singleton subject (never silently dropped).
    if one_per_subject and not did_dedup:
        metadata, abundance = _one_per_subject(
            metadata, abundance, subject_col, dedup_seed)

    # ── Study-size thresholds ─────────────────────────────────────────────────
    # Deliberately LAST among the row filters: after body-site, after the cohort
    # filter (disease / age_category), and after de-duplication -- so the
    # threshold is measured on the cohort that is actually modelled, not on the
    # raw table. Applied before prevalence, so taxa selection never sees a study
    # that is about to be dropped.
    #
    # This ORDER MATTERS and it used to be wrong. Running the threshold first
    # asks "is this study big enough overall?"; running it here asks "does this
    # study still contribute enough samples to the cohort we are modelling?" A
    # study can be large in cMD yet contribute a handful of rows to, say, the
    # IBD/CRC/T2D/healthy non-infant cohort, and only the second question keeps
    # a 5-sample batch level out of the u->z conditioner. HMC has always applied
    # its own floor twice for exactly this reason (see hmc.py); the cMD path had
    # no floor at all.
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
                  f"< {min_study_participants} participants (post-cohort-filter): "
                  f"{sorted(small)}")
        metadata  = metadata[keep]
        abundance = abundance.loc[metadata.index]

    if min_study_samples > 0:
        counts = metadata["study_name"].value_counts()
        small  = counts[counts < min_study_samples].index
        keep   = ~metadata["study_name"].isin(small)
        n_drop = int((~keep).sum())
        if n_drop > 0:
            print(f"Dropped {n_drop} samples from {len(small)} studies with "
                  f"< {min_study_samples} observations (post-cohort-filter): "
                  f"{sorted(small)}")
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

    # ── Cohort filter (row + batch-presence), AFTER prevalence (taxa selection
    # already used the FULL cohort; only N shrinks from here) ──────────────
    if batch_presence_order != "before_prevalence" and (
            batch_presence_filters or batch_presence_min_n
            or row_filter_vals or row_filter_diseases):
        keep = cohort_filter_mask(metadata, batch_col, label_col,
                                  row_filter_col, row_filter_vals,
                                  row_filter_diseases, batch_presence_filters,
                                  batch_presence_combine, batch_presence_min_n,
                                  batch_presence_min_n_scope)
        n_drop = int((~keep).sum())
        if n_drop > 0:
            print(f"cohort filter (after prevalence): kept "
                  f"{int(keep.sum())}, dropped {n_drop} samples.")
        metadata  = metadata[keep]
        abundance = abundance.loc[metadata.index]

    # Drop samples with no signal in the selected taxa
    row_sums  = abundance.sum(axis=1)
    n_dropped = (row_sums == 0).sum()
    if n_dropped > 0:
        print(f"Dropping {n_dropped} samples with no detected taxa in selected set.")
        keep      = row_sums > 0
        abundance = abundance[keep]
        metadata  = metadata.loc[abundance.index]

    if batch_presence_min_n_scope == "filtered" and batch_presence_min_n:
        keep = batch_presence_mask(metadata, batch_col, None, "AND",
                                   batch_presence_min_n)
        n_drop = int((~keep).sum())
        if n_drop > 0:
            print(f"Dropped {n_drop} samples from final cohort batches with "
                  f"< {batch_presence_min_n} filtered samples after taxa selection.")
            metadata  = metadata[keep]
            abundance = abundance.loc[metadata.index]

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
    elif row_filter_diseases and label_col == "disease":
        # row_filter_diseases already restricted rows to those whose raw (multi-label,
        # ";"-split) disease string intersects this set (cohort_filter_mask, above) --
        # but the raw string itself can still be a comorbidity-tagged compound value
        # (e.g. "CAD;T2D", "IBD;perianal_fistula") that would otherwise become its own
        # spurious s_n category. Collapse to the single canonical category from
        # row_filter_diseases that the row matched, discarding any other (non-target)
        # comorbidity tags, so s_n only ever takes the filter's own categories.
        vals = set(row_filter_diseases)
        raw  = metadata[label_col].fillna("unknown").astype(str)
        def _canonical(v):
            hits = sorted(set(v.split(";")) & vals)
            return hits[0] if hits else v
        metadata["sample_label"] = raw.apply(_canonical)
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

    # subj_n — subject grouping for the longitudinal (mixture-of-experts) encoder.
    # subject_id is only unique WITHIN a study (221 of 14,855 ids recur across
    # studies — coincidental reuse of simple numeric ids, not shared people), so
    # the grouping key is study-prefixed; a raw code would wrongly pool unrelated
    # individuals from different studies into one "subject". Missing ids become a
    # per-row singleton (each its own subject → no pooling).
    missing_mask = metadata["subject_id"].isna().to_numpy()
    subj_key = (metadata["study_name"].astype(str) + "|"
                + metadata["subject_id"].astype(str)).to_numpy(dtype=object)
    singleton_key = np.array([f"__indep_{i}" for i in metadata.index], dtype=object)
    subj_key[missing_mask] = singleton_key[missing_mask]
    metadata["subject_idx"] = pd.Categorical(subj_key).codes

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

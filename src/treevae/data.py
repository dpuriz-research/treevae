"""
treevae/data.py — Data + tree pipeline for the TreeRatioVAE.

build_dataset() ties together:
  1. load_and_preprocess()  — stool filter + species-level prevalence filter,
     restricted to taxa that
     appear in the MetaPhlAn3 tree (taxa_universe = tree tips).
  2. load_and_prune_tree()  — prune MetaPhlAn3 to the kept taxa → strictly binary.
  3. build_transform_matrices() — (n_nodes, K) left/parent masks.
  4. sample_counts()        — rel-abundance → integer counts (Multinomial depth).

Returns a TreeVAEDataset plus the tree artifacts the model needs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dataset import load_and_preprocess
from .tree import (
    get_tree_taxa,
    tree_tip_families,
    build_synonym_map,
    load_and_prune_tree,
    build_transform_matrices,
    sample_counts,
    rarefy_depth,
)


def _batch_taxon_present(props: torch.Tensor, b_n: torch.Tensor, n_batches: int) -> torch.Tensor:
    """(n_batches, K) float 0/1: whether taxon k has nonzero relative abundance in
    ANY sample of batch b, over the full retained cohort (train+val -- a cohort-level
    structural fact, same "full retained cohort" convention as the global prevalence
    filter, not train-only). Used by zi_mode="batch_wide" (see model._ZeroInflationGate)
    as a deterministic alternative to the learned per-sample zero-inflation gate."""
    K = props.shape[1]
    present = torch.zeros(n_batches, K, dtype=torch.float32)
    present.index_add_(0, b_n, (props > 0).float())
    return (present > 0).float()


def _batch_taxon_prevalence(props: torch.Tensor, b_n: torch.Tensor,
                            n_batches: int) -> torch.Tensor:
    """(n_batches, K) float in [0,1]: the empirical DETECTION FREQUENCY of taxon k
    within batch b -- i.e. the fraction of batch-b samples where taxon k has nonzero
    relative abundance. Same "full retained cohort" convention as
    ``_batch_taxon_present`` above.

    This is the graded version of that binary mask, and the parameter of
    ``zi_mode="batch_binom"`` (see model._zi_gate_mask): a taxon is kept with
    probability equal to its own empirical batch prevalence, so the structural-zero
    probability is pi(b,k) = 1 - prevalence(b,k).

    Why graded rather than binary: ``_batch_taxon_present`` asks only "was k EVER
    detected in b", which one nonzero sample satisfies -- so with hundreds of samples
    per batch it saturates to all-ones and the batch_wide gate degenerates into a
    no-op (measured: 0% of pairs masked at 1 and 4 batches, ~2% at 55-58 studies).
    The detection FREQUENCY never saturates, and having no free parameter it cannot
    DRIFT the way the learned per-sample gate does (whose pi can only ever help
    log P(x=0), so training pushes it upward -- see CLAUDE.md).

    IMPORTANT -- it does NOT avoid double-suppression, and measurement says so.
    prevalence(b,k) is the MARGINAL detection rate, so the gate alone reproduces
    real sparsity; composed with a likelihood that ALREADY generates zeros the two
    multiply. Measured on the combined 4-study cohort (gate-alone predicts
    zero_frac 0.589, real 0.567):
      DM  (natural zero_frac 0.553): composed predicts 1-(1-.589)(1-.553)=0.816,
          observed 0.749 -- badly over-suppressed, WORSE than DM with no gate.
      LTN (contributes ~no zeros itself): composed predicts ~0.589, observed
          0.568 -- correct, since there is nothing to double up with.
    So this mode suits LTN-family likelihoods, which need an external sparsity
    mechanism, and should NOT be stacked on the conjugate DM/DTM family, whose
    Beta-Binomial/Dirichlet draws already reproduce real sparsity on their own.
    """
    K = props.shape[1]
    present = torch.zeros(n_batches, K, dtype=torch.float32)
    present.index_add_(0, b_n, (props > 0).float())
    n_per_batch = torch.zeros(n_batches, dtype=torch.float32)
    n_per_batch.index_add_(0, b_n, torch.ones_like(b_n, dtype=torch.float32))
    return present / n_per_batch.clamp_min(1.0).unsqueeze(1)


def _batch_depth_pool(depth_n: torch.Tensor, b_n: torch.Tensor,
                      n_batches: int) -> tuple:
    """Dense-padded per-batch pool of real sequencing depths, for
    count_depth="n_reads" GENERATION (model._resolve_depth / bootstrap_batch_depth).

    Ragged per batch (different sample counts), so stored as
    ``(n_batches, max_pool)`` padded with zeros, plus a companion
    ``(n_batches,)`` REAL per-batch count. The padding value never matters:
    bootstrap sampling always draws its index from ``[0, batch_depth_pool_n[b])``,
    which never reaches the padded columns.
    """
    counts = [int((b_n == b).sum()) for b in range(n_batches)]
    max_pool = max(counts) if counts else 0
    pool = torch.zeros(n_batches, max(max_pool, 1), dtype=torch.float32)
    for b in range(n_batches):
        vals = depth_n[b_n == b]
        pool[b, :len(vals)] = vals
    return pool, torch.tensor(counts, dtype=torch.long)


def _load_data_families(data_dir) -> dict:
    """{taxon_id: family} from taxonomy.parquet, for the family-guarded synonym
    stage.  Returns {} if the file is absent (e.g. non-cMD data sources)."""
    p = Path(data_dir) / "taxonomy.parquet"
    if not p.exists():
        return {}
    tx = pd.read_parquet(p, columns=["taxon_id", "family"])
    return {r.taxon_id: (r.family if isinstance(r.family, str) else "")
            for r in tx.itertuples()}


def _parquet_columns(path) -> list:
    """Column names from a parquet file's metadata, without loading the data.

    Uses whichever engine pandas has (pyarrow or fastparquet); falls back to a
    full read if neither metadata path is available.
    """
    path = str(path)
    try:
        import pyarrow.parquet as pq
        return list(pq.ParquetFile(path).schema.names)
    except Exception:
        pass
    try:
        from fastparquet import ParquetFile
        return list(ParquetFile(path).columns)
    except Exception:
        return list(pd.read_parquet(path).columns)


class TreeVAEDataset(Dataset):
    """One row = one sample: (counts (K,), proportions (K,), batch idx, label idx,
    subject idx).

    ``subj_n`` groups repeated samples from the same individual for the
    longitudinal mixture-of-experts encoder (model ``sample_mode="moe"``). When
    absent (sources with no per-sample subject info, e.g. HMC) it defaults to a
    per-row singleton (each sample its own subject), so MoE degrades exactly to
    the i.i.d. encoder.
    """

    def __init__(self, counts: torch.Tensor, proportions: torch.Tensor,
                 b_n: torch.Tensor, s_n: torch.Tensor = None,
                 subj_n: torch.Tensor = None):
        self.counts = counts.float()
        self.props  = proportions.float()
        self.b_n    = b_n.long()
        N = len(counts)
        self.s_n = s_n.long() if s_n is not None else torch.zeros(N, dtype=torch.long)
        self.subj = (subj_n.long() if subj_n is not None
                     else torch.arange(N, dtype=torch.long))

    def __len__(self):
        return len(self.counts)

    def __getitem__(self, idx):
        return (self.counts[idx], self.props[idx], self.b_n[idx], self.s_n[idx],
                self.subj[idx])


def build_dataset(
    data_dir:        str,
    tree_path:       str,
    min_prevalence:  float = 0.15,
    top_n:           int   = None,   # None = keep all taxa clearing min_prevalence
    rand_n:          int   = 0,
    body_site:       str   = "stool",
    # int: every row resampled to this fixed depth (legacy). "n_reads": each
    # row resampled to its OWN real cMD sequencing depth (metadata's
    # number_reads), so heterogeneous depth is real data, not one fixed value.
    count_depth          = 100_000,
    # Real-depth QC floor, active only under count_depth="n_reads" — see the
    # comment at its use site in dataset.load_and_preprocess for why (4 of
    # 22,584 stool samples carry number_reads==0; the lowest genuine nonzero
    # value in the active cohorts is HMP_2019_ibdmdb at 17,044). 10,000 clears
    # every real row and only the true zero-depth outliers.
    min_real_depth:  int   = 10_000,
    # Per-row rarefaction: scale each row's OWN depth by this fraction. Only
    # meaningful on a real-depth path; see rarefy_depth for what it is for.
    rarefy_frac:     float = 1.0,
    min_rarefied_depth: int = 10,
    # Smooth floor for that scaling (tree.rarefy_depth): None keeps the hard clamp.
    rarefy_soft_floor: float = None,
    rarefy_soft_power: float = 4.0,
    min_richness:    int   = 0,
    seed:            int   = 42,
    exclude_studies: list  = None,
    include_studies: list  = None,
    min_study_participants: int = 0,
    min_study_samples:      int = 0,
    batch_col              = "study_name",
    label_col              = "disease",
    batch_presence_filters: list = None,
    batch_presence_combine: str  = "AND",
    batch_presence_min_n:   int  = 0,
    batch_presence_min_n_scope: str = "all",
    batch_presence_order:   str  = "after_prevalence",
    row_filter_col:      str  = None,
    row_filter_vals:     list = None,
    row_filter_diseases: list = None,
    one_per_subject:     bool = False,
    subject_col:         str  = "subject_id",
    dedup_seed:          int  = 0,
    dedup_before_cohort_filter: bool = False,
    # An exact taxon list (data column names, e.g. another bundle's ``taxa``)
    # in place of the prevalence selection, so cohorts built from different
    # rows -- one study alone vs several pooled -- share one feature set.
    taxa_override: list = None,
    include_samples: list = None,
) -> dict:
    """
    Build the count dataset + tree transform artifacts.

    Returns a dict with:
      dataset      : TreeVAEDataset
      left_mask    : (n_nodes, K) float tensor
      parent_mask  : (n_nodes, K) float tensor
      node_order   : list[str]   (n_nodes,)
      taxa         : list[str]   (K,)
      b_n          : (N,) long tensor (study/batch index)
      n_batches    : int
      K, n_nodes   : ints
      batch_taxon_present : (n_batches, K) float 0/1 — whether taxon k has
                     nonzero relative abundance in ANY sample of batch b, over
                     the full retained cohort. Used by zi_mode="batch_wide"
                     (every gated model) as a deterministic structural-absence
                     mask; computed unconditionally since it's a cheap
                     index_add_ over the already-materialized props tensor.
      batch_depth_pool, batch_depth_pool_n : None unless count_depth="n_reads",
                     in which case (n_batches, max_pool) real-depth pool and its
                     (n_batches,) valid-length, for generation-time bootstrap
                     sampling (model._resolve_depth / tree.bootstrap_batch_depth).
      metadata     : sample metadata DataFrame
    """
    # 1. reconcile names: taxa universe = data taxa REACHABLE in the tree
    #    (exact match ∪ synonym-recovered renames).  This applies the tree
    #    restriction FIRST; the prevalence threshold then selects the most
    #    common among the reachable taxa.
    data_cols = [c for c in _parquet_columns(
        Path(data_dir) / "relative_abundance.parquet")
        if c.startswith("species:")]
    tree_taxa = get_tree_taxa(tree_path)                       # old tip names
    synonyms  = build_synonym_map(                             # {old: current}
        tree_taxa, data_cols,
        tree_family=tree_tip_families(tree_path),
        data_family=_load_data_families(data_dir),
    )
    reachable = (set(data_cols) & set(tree_taxa)) | set(synonyms.values())
    print(f"[treevae] tree-reachable taxa: {len(reachable)} "
          f"(exact {len(set(data_cols) & set(tree_taxa))} + "
          f"synonym-recovered {len(synonyms)})")

    # 2. preprocess: stool + prevalence>=min among reachable taxa
    is_n_reads = isinstance(count_depth, str) and count_depth == "n_reads"
    data = load_and_preprocess(
        data_dir        = Path(data_dir),
        top_n           = top_n,
        rand_n          = rand_n,
        body_site       = body_site,
        seed            = seed,
        taxa_universe   = reachable,
        min_prevalence  = min_prevalence,
        # UNGATED 2026-09-23. This used to be applied only under
        # count_depth="n_reads", on the reasoning that a fixed depth ignores the
        # real one so a floor on it filters a quantity the model never sees. That
        # is exactly backwards for the failure it prevents: `count_depth`
        # RESAMPLES every row to the fixed depth from its relative abundances, so
        # without the floor a 0-read row is INFLATED into a 100,000-count
        # observation the likelihood treats as maximally confident -- the same
        # inflation hmc.py's own min_depth exists to stop. It also keeps a
        # fixed-depth cohort ROW-MATCHED to its real-depth counterpart: measured,
        # the gate cost combined10 4 extra rows (7,850 -> 7,854) and
        # disease_nonnewborn 4 (10,060 -> 10,064), all of them rows whose real
        # depth is below the floor or missing entirely.
        #
        # Consequence for what is already on disk: the fixed-depth arms of
        # sec331_rootdepth were trained BEFORE this change and carry those extra
        # rows, so they are not row-matched to anything trained after it.
        min_real_depth  = min_real_depth,
        min_richness    = min_richness,
        exclude_studies = exclude_studies,
        include_studies = include_studies,
        min_study_participants = min_study_participants,
        min_study_samples      = min_study_samples,
        batch_col       = batch_col,
        label_col       = label_col,
        batch_presence_filters = batch_presence_filters,
        batch_presence_combine = batch_presence_combine,
        batch_presence_min_n   = batch_presence_min_n,
        batch_presence_min_n_scope = batch_presence_min_n_scope,
        batch_presence_order   = batch_presence_order,
        row_filter_col      = row_filter_col,
        row_filter_vals     = row_filter_vals,
        row_filter_diseases = row_filter_diseases,
        one_per_subject     = one_per_subject,
        subject_col         = subject_col,
        dedup_seed          = dedup_seed,
        dedup_before_cohort_filter = dedup_before_cohort_filter,
        taxa_override       = taxa_override,
        include_samples     = include_samples,
    )
    taxa      = data["taxa"]
    if taxa_override is not None and list(taxa) != [t for t in taxa_override if t in taxa]:
        raise ValueError("taxa_override: the selected taxa do not follow the override list")
    if taxa_override is not None and len(taxa) != len(taxa_override):
        missing = [t for t in taxa_override if t not in taxa]
        raise ValueError(f"taxa_override: {len(missing)} listed taxa are not in this "
                         f"cohort's data/tree universe, e.g. {missing[:3]}")
    abundance = data["abundance"].values.astype(np.float32)   # (N, K), normalised

    # 3. prune tree to selected taxa (synonyms map renamed taxa to old tips),
    #    build transform matrices
    tree, matched = load_and_prune_tree(tree_path, taxa, synonyms=synonyms)
    if matched != taxa:
        # Re-align abundance columns to the matched order (load_and_prune_tree
        # preserves taxa order, so this is normally a no-op).
        idx       = [taxa.index(t) for t in matched]
        abundance = abundance[:, idx]
        taxa      = matched
    left_mask, parent_mask, node_order, node_branch_length = build_transform_matrices(tree, taxa)
    # 4. relative abundance → integer counts
    torch.manual_seed(seed)
    props  = torch.from_numpy(abundance)
    if is_n_reads:
        # Real per-sample depth: metadata survived load_and_preprocess's every
        # filter index-aligned with abundance (see its docstring), so this is a
        # direct, order-preserving lookup -- no separate join needed.
        depth_n = torch.as_tensor(data["metadata"]["number_reads"].to_numpy(),
                                  dtype=torch.float32)
        depth_n = rarefy_depth(depth_n, rarefy_frac, min_rarefied_depth,
                               rarefy_soft_floor, rarefy_soft_power)
        counts = sample_counts(props, depth=depth_n)
    else:
        counts = sample_counts(props, depth=count_depth)

    b_n = torch.from_numpy(data["b_n"]).long()
    s_n = torch.from_numpy(data["s_n"]).long()
    subj_n = torch.from_numpy(data["subj_n"]).long()
    n_subjects = int(subj_n.max().item()) + 1 if len(subj_n) else 0
    dataset = TreeVAEDataset(counts, props, b_n, s_n, subj_n)
    batch_taxon_present = _batch_taxon_present(props, b_n, int(data["n_batches"]))
    batch_taxon_prev    = _batch_taxon_prevalence(props, b_n, int(data["n_batches"]))
    if is_n_reads:
        batch_depth_pool, batch_depth_pool_n = _batch_depth_pool(
            depth_n, b_n, int(data["n_batches"]))
    else:
        batch_depth_pool, batch_depth_pool_n = None, None

    K       = len(taxa)
    n_nodes = left_mask.shape[0]
    n_labels = int(data["n_samples"])
    depth_desc = "n_reads (real per-sample depth)" if is_n_reads else count_depth
    print(f"[treevae] N={len(dataset)}  K={K} taxa  n_nodes={n_nodes}  "
          f"batches={data['n_batches']}  labels={n_labels}  depth={depth_desc}")

    return dict(
        dataset     = dataset,
        left_mask   = left_mask,
        parent_mask = parent_mask,
        node_order  = node_order,
        node_branch_length = node_branch_length,
        batch_taxon_present = batch_taxon_present,
        batch_taxon_prev    = batch_taxon_prev,
        batch_depth_pool    = batch_depth_pool,
        batch_depth_pool_n  = batch_depth_pool_n,
        taxa        = taxa,
        b_n         = b_n,
        s_n         = s_n,
        subj_n      = subj_n,
        n_subjects  = n_subjects,
        n_batches   = int(data["n_batches"]),
        n_labels    = n_labels,
        K           = K,
        n_nodes     = n_nodes,
        metadata    = data["metadata"],
    )

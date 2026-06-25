"""
treevae/data.py — Data + tree pipeline for the TreeRatioVAE.

build_dataset() ties together:
  1. load_and_preprocess()  — stool filter + species-level prevalence filter
     (TaxaPLN-style, at the dataset's 5% threshold), restricted to taxa that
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
)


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
    """One row = one sample: (counts (K,), proportions (K,), batch index, label index)."""

    def __init__(self, counts: torch.Tensor, proportions: torch.Tensor,
                 b_n: torch.Tensor, s_n: torch.Tensor = None):
        self.counts = counts.float()
        self.props  = proportions.float()
        self.b_n    = b_n.long()
        N = len(counts)
        self.s_n = s_n.long() if s_n is not None else torch.zeros(N, dtype=torch.long)

    def __len__(self):
        return len(self.counts)

    def __getitem__(self, idx):
        return self.counts[idx], self.props[idx], self.b_n[idx], self.s_n[idx]


def build_dataset(
    data_dir:        str,
    tree_path:       str,
    min_prevalence:  float = 0.15,
    body_site:       str   = "stool",
    count_depth:     int   = 100_000,
    seed:            int   = 42,
    exclude_studies: list  = None,
    include_studies: list  = None,
    min_study_participants: int = 0,
    batch_col              = "study_name",
    label_col              = "disease",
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
    data = load_and_preprocess(
        data_dir        = Path(data_dir),
        top_n           = None,          # keep all qualifying taxa
        rand_n          = 0,
        body_site       = body_site,
        seed            = seed,
        taxa_universe   = reachable,
        min_prevalence  = min_prevalence,
        exclude_studies = exclude_studies,
        include_studies = include_studies,
        min_study_participants = min_study_participants,
        batch_col       = batch_col,
        label_col       = label_col,
    )
    taxa      = data["taxa"]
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
    left_mask, parent_mask, node_order = build_transform_matrices(tree, taxa)

    # 4. relative abundance → integer counts (TaxaPLN convention)
    torch.manual_seed(seed)
    props  = torch.from_numpy(abundance)
    counts = sample_counts(props, depth=count_depth)

    b_n = torch.from_numpy(data["b_n"]).long()
    s_n = torch.from_numpy(data["s_n"]).long()
    dataset = TreeVAEDataset(counts, props, b_n, s_n)

    K       = len(taxa)
    n_nodes = left_mask.shape[0]
    n_labels = int(data["n_samples"])
    print(f"[treevae] N={len(dataset)}  K={K} taxa  n_nodes={n_nodes}  "
          f"batches={data['n_batches']}  labels={n_labels}  depth={count_depth}")

    return dict(
        dataset     = dataset,
        left_mask   = left_mask,
        parent_mask = parent_mask,
        node_order  = node_order,
        taxa        = taxa,
        b_n         = b_n,
        s_n         = s_n,
        n_batches   = int(data["n_batches"]),
        n_labels    = n_labels,
        K           = K,
        n_nodes     = n_nodes,
        metadata    = data["metadata"],
    )

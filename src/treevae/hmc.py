"""
treevae/hmc.py — Data + tree pipeline for the Human Microbiome Compendium (HMC).

The HMC (https://doi.org/10.1016/j.cell.2024.12.017) is a uniformly-processed
collection of 16S rRNA gut-microbiome samples.  It is shaped very differently
from curatedMetagenomicData (the default `treevae.data.build_dataset` source):

  - `taxonomic_table.csv.gz` — read counts, one row per sample, one column per
    *genus-level* taxon.  Column headers are full lineage strings,
    'Bacteria.Bacillota.Clostridia.Eubacteriales.Lachnospiraceae.Blautia';
    missing ranks are 'NA'.  The `sample` column is '{project}_{srr}'.
  - `sample_metadata.tsv` — per-sample metadata (project = BioProject = batch).
  - `projects.csv` — project-level metadata (`sample_type`, `condition`, …); the
    stool filter is applied here because body-site is annotated per project.

There is no species Newick tree, so the phylogeny is built directly from the
lineage strings with `build_taxonomy_tree` (genus-level taxonomy → binary tree).
Everything downstream (transform matrices, count sampling, the TreeRatioVAE) is
identical to the curatedMetagenomicData path, so `build_hmc_dataset` returns the
same bundle dict as `build_dataset` and trains with the same model/scripts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .tree import (
    build_taxonomy_tree,
    prune_tree_to_genera,
    build_transform_matrices,
    sample_counts,
)
from .data import TreeVAEDataset


def _stool_projects(projects: pd.DataFrame, sample_type_kw: str) -> set:
    """Projects whose annotated sample_type contains ``sample_type_kw`` (e.g. 'stool')."""
    st = projects["sample_type"].fillna("").str.lower()
    keep = projects.loc[st.str.contains(sample_type_kw.lower()), "project"]
    return set(keep)


def build_hmc_dataset(
    data_dir:        str,
    min_prevalence:  float = 0.15,
    sample_type:     str   = "stool",
    count_depth:     int   = 100_000,
    seed:            int   = 42,
    exclude_studies: list  = None,
    regions:         list  = None,
    min_study_samples: int = 0,
    max_samples:     int   = None,
    chunksize:       int   = 20_000,
    tree_mode:       str   = "metaphlan",
    tree_path:       str   = None,
    batch_col              = "project",
) -> dict:
    """
    Build the HMC count dataset + tree transform artifacts.

    Parameters mirror ``treevae.data.build_dataset`` where they overlap.

    sample_type   : project-level body-site keyword (substring, case-insensitive);
                    None keeps every project.
    regions       : optional allowlist of sample_metadata ``region`` values.
    exclude_studies / min_study_samples : drop BioProjects from train + eval.
    max_samples   : optional random cap on #samples (memory / smoke runs).
    tree_mode     : "metaphlan" (default) — prune the MetaPhlAn3 species tree
                    (``tree_path``) to a genus-level topology over the HMC taxa,
                    keeping only genera present in the tree; "taxonomy" — build the
                    tree directly from the lineage strings (keeps all taxa).
    tree_path     : MetaPhlAn3 Newick path (required for tree_mode="metaphlan").

    Returns the same dict shape as ``build_dataset``:
      dataset, left_mask, parent_mask, node_order, taxa, b_n, n_batches,
      K, n_nodes, metadata.
    """
    data_dir = Path(data_dir)
    table_path = data_dir / "taxonomic_table.csv.gz"

    # ── 1. metadata → keep-set of samples + their batch (BioProject) ───────────
    md = pd.read_csv(data_dir / "sample_metadata.tsv", sep="\t")
    proj = pd.read_csv(data_dir / "projects.csv")
    md["sample"] = md["project"].astype(str) + "_" + md["srr"].astype(str)

    if sample_type:
        keep_proj = _stool_projects(proj, sample_type)
        md = md[md["project"].isin(keep_proj)]
        print(f"[hmc] {sample_type!r} projects: {len(keep_proj)}  → {len(md)} samples")
    if regions:
        md = md[md["region"].isin(set(regions))]
        print(f"[hmc] region filter {regions} → {len(md)} samples")
    if exclude_studies:
        excl = set(exclude_studies)
        md = md[~md["project"].isin(excl)]
        print(f"[hmc] excluded {len(excl & set(proj['project']))} studies → {len(md)} samples")
    if min_study_samples > 0:
        vc = md["project"].value_counts()
        md = md[md["project"].isin(vc[vc >= min_study_samples].index)]
        print(f"[hmc] ≥{min_study_samples} samples/study → {len(md)} samples")
    if max_samples and len(md) > max_samples:
        md = md.sample(n=max_samples, random_state=seed)
        print(f"[hmc] subsampled to {len(md)} samples")

    keep_proj_by_sample = dict(zip(md["sample"], md["project"]))
    keep_samples = set(keep_proj_by_sample)
    if len(keep_samples) < 10:
        raise ValueError(f"Only {len(keep_samples)} samples after filtering — check filters.")

    # ── 2. pass 1: prevalence over the kept samples (chunked, low memory) ───────
    header = pd.read_csv(table_path, index_col=0, nrows=0)
    taxa_cols = [c for c in header.columns if c != "sample"]
    nnz   = np.zeros(len(taxa_cols), dtype=np.int64)
    n_kept = 0
    for chunk in pd.read_csv(table_path, index_col=0, chunksize=chunksize):
        chunk = chunk[chunk["sample"].isin(keep_samples)]
        if chunk.empty:
            continue
        vals = chunk[taxa_cols].to_numpy()
        nnz += (vals > 0).sum(axis=0)
        n_kept += len(chunk)
    prevalence = nnz / max(n_kept, 1)
    sel_mask = prevalence >= min_prevalence
    taxa = [t for t, keep in zip(taxa_cols, sel_mask) if keep]
    if len(taxa) < 4:
        raise ValueError(f"Only {len(taxa)} taxa ≥ prevalence {min_prevalence}; lower the threshold.")
    print(f"[hmc] prevalence≥{min_prevalence}: K={len(taxa)} taxa "
          f"(of {len(taxa_cols)}), from N={n_kept} samples")

    # ── 3. pass 2: read only the selected taxa, aligned to kept samples ─────────
    rows, order = [], []
    for chunk in pd.read_csv(table_path, usecols=["sample"] + taxa, chunksize=chunksize):
        chunk = chunk[chunk["sample"].isin(keep_samples)]
        if chunk.empty:
            continue
        order.extend(chunk["sample"].tolist())
        rows.append(chunk[taxa].to_numpy(dtype=np.float32))
    counts_raw = np.concatenate(rows, axis=0)

    # ── 4. tree (cmd MetaPhlAn3 tree pruned to genera, or taxonomy from lineage)─
    if tree_mode == "metaphlan":
        if tree_path is None:
            raise ValueError("tree_mode='metaphlan' requires tree_path.")
        tree, matched = prune_tree_to_genera(tree_path, taxa)
        if matched != taxa:                       # keep only tree-matched genera
            idx        = [taxa.index(t) for t in matched]
            counts_raw = counts_raw[:, idx]
            taxa       = matched
        print(f"[hmc] MetaPhlAn3 tree (genus): kept K={len(taxa)} of selected genera")
    elif tree_mode == "taxonomy":
        tree = build_taxonomy_tree(taxa)
    else:
        raise ValueError(f"unknown tree_mode {tree_mode!r} ('metaphlan' or 'taxonomy')")

    # drop samples with no reads in the retained taxa (renormalise after any drop)
    row_tot = counts_raw.sum(axis=1)
    nz      = row_tot > 0
    if not nz.all():
        print(f"[hmc] dropping {int((~nz).sum())} samples with no reads in retained taxa")
        counts_raw = counts_raw[nz]
        order      = [s for s, keep in zip(order, nz) if keep]
    props_np = counts_raw / counts_raw.sum(axis=1, keepdims=True)

    left_mask, parent_mask, node_order = build_transform_matrices(tree, taxa)

    # conditioning covariate (MrVI s_n): batch_col is a metadata column (default
    # 'project'/BioProject) or a list of columns to concatenate.
    cols = [batch_col] if isinstance(batch_col, str) else list(batch_col)
    cols = [c for c in cols if c in md.columns] or ["project"]
    md_b = md.set_index("sample")
    lab  = md_b[cols[0]].fillna("unknown").astype(str)
    for c in cols[1:]:
        lab = lab + "|" + md_b[c].fillna("unknown").astype(str)
    sample_to_label = lab.to_dict()
    batch_label = pd.Series([sample_to_label[s] for s in order])
    b_codes     = pd.Categorical(batch_label)
    b_n         = torch.from_numpy(b_codes.codes.astype(np.int64))
    n_batches   = len(b_codes.categories)
    print(f"[hmc] conditioning covariate (s_n) = {cols}: {n_batches} levels")

    # ── 5. proportions → integer counts (fixed depth, TaxaPLN convention) ───────
    torch.manual_seed(seed)
    props  = torch.from_numpy(props_np)
    counts = sample_counts(props, depth=count_depth)
    dataset = TreeVAEDataset(counts, props, b_n)

    K       = len(taxa)
    n_nodes = left_mask.shape[0]
    print(f"[hmc] N={len(dataset)}  K={K} taxa  n_nodes={n_nodes}  "
          f"batches={n_batches}  depth={count_depth}")

    metadata = md.set_index("sample").reindex(order)
    # batch_idx / batch_label so the eval scripts show readable BioProject labels
    metadata["batch_idx"]   = b_n.numpy()
    metadata["batch_label"] = batch_label.values
    return dict(
        dataset     = dataset,
        left_mask   = left_mask,
        parent_mask = parent_mask,
        node_order  = node_order,
        taxa        = taxa,
        b_n         = b_n,
        n_batches   = int(n_batches),
        K           = K,
        n_nodes     = n_nodes,
        metadata    = metadata,
    )

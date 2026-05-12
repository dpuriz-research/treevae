"""
mrvi_ltn/tree.py — Phylogenetic tree utilities for the LTN model.

Handles:
  - Loading and pruning the MetaPhlAn3 Newick tree to dataset taxa
  - Building the (n_nodes × K) transform matrices for the binomial decomposition
  - Computing the LTN log-likelihood (binomial at each interior tree node)
"""

import logging
from collections import deque
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

try:
    import sys as _sys
    if _sys.version_info >= (3, 13):
        # cgi was removed in Python 3.13; ete3 3.1.x imports it in its web
        # plugin, which we never use. Inject a minimal stub so ete3 loads.
        import types as _types
        _cgi = _types.ModuleType("cgi")
        _cgi.FieldStorage = object
        _sys.modules.setdefault("cgi", _cgi)
    import ete3
except ImportError:
    raise ImportError(
        "ete3 is required for phylogenetic tree handling. "
        "Install with: pip install ete3"
    )

log = logging.getLogger(__name__)


# ── Name conversion ───────────────────────────────────────────────────────────

def _tip_to_dataset_key(tip_name: str) -> Optional[str]:
    """
    Convert a MetaPhlAn3 full-path tip label to a curatedMetagenomicData column name.

    e.g. 'k__Bacteria|p__Firmicutes|...|s__Faecalibacterium_prausnitzii'
         → 'species:Faecalibacterium prausnitzii'

    Returns None if no s__ component is found.
    """
    for part in reversed(tip_name.split("|")):
        if part.startswith("s__"):
            species = part[3:].replace("_", " ")
            return f"species:{species}"
    return None


# ── Balanced binary tree (no Newick file needed) ─────────────────────────────

def build_balanced_tree(taxa_names: list):
    """
    Build a balanced binary tree over taxa_names in O(K log K).
    Leaves are sorted alphabetically so the result is deterministic.
    Interior nodes are unnamed; build_transform_matrices handles that.
    """
    def _rec(names):
        if len(names) == 1:
            t = ete3.Tree()
            t.name = names[0]
            return t
        mid = len(names) // 2
        t = ete3.Tree()
        t.add_child(_rec(names[:mid]))
        t.add_child(_rec(names[mid:]))
        return t

    sorted_names = sorted(taxa_names)
    tree = _rec(sorted_names)
    log.info(f"Built balanced binary tree: {len(taxa_names)} leaves, "
             f"{len(taxa_names) - 1} interior nodes.")
    return tree


# ── Tree tip lookup (no pruning) ─────────────────────────────────────────────

def get_tree_taxa(nwk_path: str) -> list:
    """
    Return all dataset-format taxon keys present in the Newick tree,
    without loading or pruning the full tree structure.
    """
    tree = ete3.Tree(str(nwk_path), format=1)
    keys = []
    for leaf in tree.get_leaves():
        key = _tip_to_dataset_key(leaf.name)
        if key is not None:
            keys.append(key)
    log.info(f"Tree contains {len(keys)} species-level tips.")
    return keys


# ── Tree loading and pruning ──────────────────────────────────────────────────

def load_and_prune_tree(
    nwk_path: str,
    taxa_names: list,
) -> tuple:
    """
    Load the MetaPhlAn3 Newick tree and prune it to the given dataset taxa.

    Parameters
    ----------
    nwk_path   : path to the .nwk Newick file
    taxa_names : list of dataset column names (format 'species:Genus species')

    Returns
    -------
    (pruned_tree, matched_taxa)
      pruned_tree  : ete3.Tree — strictly binary tree pruned to matched taxa
      matched_taxa : list[str] — subset of taxa_names found in the tree,
                     in the same order as taxa_names (for reproducibility)
    """
    tree = ete3.Tree(str(nwk_path), format=1)

    # Build mapping: dataset_key → tip_name
    ds_key_to_tip: dict[str, str] = {}
    for leaf in tree.get_leaves():
        key = _tip_to_dataset_key(leaf.name)
        if key is not None:
            ds_key_to_tip[key] = leaf.name

    # Intersect requested taxa with tree tips (preserve order of taxa_names)
    matched = [t for t in taxa_names if t in ds_key_to_tip]
    missing = [t for t in taxa_names if t not in ds_key_to_tip]

    if missing:
        log.warning(
            f"{len(missing)} taxa not found in tree and will be dropped: "
            f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
        )
    if len(matched) < 4:
        raise ValueError(
            f"Only {len(matched)} taxa matched the tree (need ≥ 4). "
            "Check that taxa names use the 'species:Genus species' format."
        )

    log.info(f"Matched {len(matched)}/{len(taxa_names)} taxa to tree tips.")

    # Prune tree to matched tips.
    # preserve_branch_length=False is dramatically faster on large trees
    # (MetaPhlAn3 has ~99k tips); branch lengths are unused by LTN.
    tips_to_keep = [ds_key_to_tip[t] for t in matched]
    log.info(f"Pruning tree to {len(tips_to_keep)} tips (this may take ~30s)…")
    tree.prune(tips_to_keep, preserve_branch_length=False)
    log.info("Pruning done.")

    # Resolve any polytomies so every interior node has exactly 2 children.
    # ete3.resolve_polytomy adds zero-length branches to make the tree strictly
    # binary — required because LTN needs exactly K-1 interior nodes.
    n_before = sum(1 for n in tree.traverse() if not n.is_leaf())
    tree.resolve_polytomy(recursive=True)
    n_after  = sum(1 for n in tree.traverse() if not n.is_leaf())
    if n_after != n_before:
        log.info(f"resolve_polytomy added {n_after - n_before} interior nodes "
                 f"({n_before} → {n_after}) to binarise {len(matched)}-leaf tree.")

    # Validate: binary tree must have exactly K-1 interior nodes
    K = len(matched)
    n_interior = sum(1 for n in tree.traverse() if not n.is_leaf())
    if n_interior != K - 1:
        raise RuntimeError(
            f"Tree is not strictly binary after resolve_polytomy: "
            f"{n_interior} interior nodes for {K} leaves (expected {K - 1}). "
            "Check that the Newick file and ete3 version are compatible."
        )
    log.info(f"Binary tree verified: {K} leaves, {n_interior} interior nodes.")

    return tree, matched


# ── Transform matrices ────────────────────────────────────────────────────────

def build_transform_matrices(
    tree,
    taxa_names: list,
) -> tuple:
    """
    Build the (n_nodes, K) binary transform matrices for the LTN decomposition.

    Interior nodes are ordered BFS (level-order) from root.  Column j
    corresponds to taxa_names[j].

    Parameters
    ----------
    tree       : ete3.Tree, pruned and binary
    taxa_names : list[str] of length K — defines column ordering

    Returns
    -------
    left_mask   : float32 Tensor (n_nodes, K)
                  left_mask[i, j] = 1 iff leaf j is in the LEFT subtree of node i
    parent_mask : float32 Tensor (n_nodes, K)
                  parent_mask[i, j] = 1 iff leaf j is anywhere in the subtree of node i
    node_order  : list[str] of length n_nodes — interior node labels (BFS order)
    """
    K = len(taxa_names)
    taxon_idx = {name: i for i, name in enumerate(taxa_names)}

    # Map tree tip name → column index via the dataset key
    tip_to_col: dict[str, int] = {}
    for leaf in tree.get_leaves():
        # Try MetaPhlAn3 pipe-delimited format first; fall back to direct name
        # (used when the tree was built with build_balanced_tree).
        key = _tip_to_dataset_key(leaf.name) or leaf.name
        if key in taxon_idx:
            tip_to_col[leaf.name] = taxon_idx[key]

    # Collect interior nodes in BFS order
    interior_nodes = []
    queue: deque = deque([tree])
    while queue:
        node = queue.popleft()
        if not node.is_leaf():
            interior_nodes.append(node)
            for child in node.children:
                queue.append(child)

    n_nodes = len(interior_nodes)
    left_mask_np   = np.zeros((n_nodes, K), dtype=np.float32)
    parent_mask_np = np.zeros((n_nodes, K), dtype=np.float32)
    node_order: list[str] = []

    for i, node in enumerate(interior_nodes):
        label = node.name if node.name else f"node_{i}"
        node_order.append(label)

        left_child = node.children[0]

        for leaf in node.get_leaves():
            col = tip_to_col.get(leaf.name)
            if col is not None:
                parent_mask_np[i, col] = 1.0

        for leaf in left_child.get_leaves():
            col = tip_to_col.get(leaf.name)
            if col is not None:
                left_mask_np[i, col] = 1.0

    log.info(f"Built transform matrices: {n_nodes} interior nodes × {K} taxa.")
    return (
        torch.from_numpy(left_mask_np),
        torch.from_numpy(parent_mask_np),
        node_order,
    )


# ── LTN log-likelihood ────────────────────────────────────────────────────────

def ltn_log_likelihood(
    x_abs:       torch.Tensor,  # (B, K)  absolute counts (float)
    psi:         torch.Tensor,  # (B, n_nodes)  log-odds at each interior node
    left_mask:   torch.Tensor,  # (n_nodes, K)
    parent_mask: torch.Tensor,  # (n_nodes, K)
) -> torch.Tensor:              # (B,)
    """
    Binomial log-likelihood summed over all interior tree nodes.

      log p(x | ψ) = Σ_A [ y_left(A)·log σ(ψ(A)) + y_right(A)·log σ(−ψ(A)) ]

    Nodes where y_parent(A) = 0 (no counts in that subtree) contribute zero.
    The log C(n, k) combinatorial term is omitted — constant w.r.t. ψ.
    """
    y_left   = x_abs @ left_mask.t()           # (B, n_nodes)
    y_parent = x_abs @ parent_mask.t()         # (B, n_nodes)
    y_right  = y_parent - y_left

    log_lik_nodes = y_left * F.logsigmoid(psi) + y_right * F.logsigmoid(-psi)

    # Zero out silent nodes (no counts → no signal, avoid NaN from 0 * -inf)
    active = (y_parent > 0).float()
    return (log_lik_nodes * active).sum(dim=-1)  # (B,)

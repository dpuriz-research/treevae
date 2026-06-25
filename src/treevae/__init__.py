"""
treevae — Tree-Ratio VAE for batch-conditional microbiome generation.

A single generative model for microbiome relative-abundance data:
  - tree-ratio transform (binomial log-odds) down the MetaPhlAn3 phylogenetic tree
  - amortized Gaussian VAE with FiLM conditioning on study/sequencing batch
  - generation conditioned on a chosen batch (prior or VAMP sampling)

Public API:
  build_dataset            — curatedMetagenomicData pipeline (treevae.data)
  build_hmc_dataset        — Human Microbiome Compendium pipeline (treevae.hmc)
  load_bundle              — config-dispatched data+tree builder (treevae.loader)
  TreeRatioVAE             — the model (treevae.model)
  tree-ratio utilities     — treevae.tree
"""

from .tree import (
    get_tree_taxa,
    tree_tip_families,
    build_synonym_map,
    build_taxonomy_tree,
    load_and_prune_tree,
    build_transform_matrices,
    ltn_log_likelihood,
    empirical_psi,
    tree_ratio_to_proportions,
    sample_counts,
)
from .data import build_dataset, TreeVAEDataset
from .hmc import build_hmc_dataset
from .loader import load_bundle, build_model
from .model import TreeRatioVAE, FlatVAE
from .dm import TreeDMVAE, FlatDMVAE
from .mbgan import MBGAN

__all__ = [
    "get_tree_taxa",
    "tree_tip_families",
    "build_synonym_map",
    "build_taxonomy_tree",
    "load_and_prune_tree",
    "build_transform_matrices",
    "ltn_log_likelihood",
    "empirical_psi",
    "tree_ratio_to_proportions",
    "sample_counts",
    "build_dataset",
    "build_hmc_dataset",
    "load_bundle",
    "build_model",
    "TreeVAEDataset",
    "TreeRatioVAE",
    "FlatVAE",
    "TreeDMVAE",
    "FlatDMVAE",
    "MBGAN",
]

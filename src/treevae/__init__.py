"""
treevae — generative models for microbiome compositions, conditioned on batch.

Every model here has exactly ONE modelled covariate, s_n = the study/sequencing
batch, entering MrVI-style through a cross-attention u→z residual on a
batch-corrected latent u (see model.py).  Phenotype metadata is carried through
for evaluation but never conditioned on.

  - tree-ratio transform (binomial log-odds) down the phylogenetic tree
  - amortized Gaussian VAE, covariate-free decoder
  - generation conditioned on a chosen batch (prior or VAMP sampling)
  - two objectives: plain ELBO, or ELBO + the MrVI latent-deviation penalty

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
from .loader import load_bundle, build_model, bundle_signature
from .model import TreeRatioVAE, FlatVAE, LOSS_MODES
from .dm import TreeDMVAE, FlatDMVAE
from .mbgan import MBGAN
from .ltn_cov import LTNCovVAE, LNCovVAE
from . import eval_metrics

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
    "bundle_signature",
    "build_model",
    "TreeVAEDataset",
    "TreeRatioVAE",
    "FlatVAE",
    "TreeDMVAE",
    "FlatDMVAE",
    "MBGAN",
    "LTNCovVAE",
    "LNCovVAE",
    "LOSS_MODES",
    "eval_metrics",
]

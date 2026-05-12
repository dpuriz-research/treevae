"""
mrvi_ltn — MrVI-LTN: Logistic-Tree Normal model with MrVI latent structure.

Generative model
----------------
  q(u_n | x_n, s_n)               FiLM encoder
  z_n = z_base + g(u_n, s_n, age_cat_n)
  h_n = z_n + g^{z→h}_θ(z_n, b_n)          batch correction (MrVI)
  ψ_n ~ N(μ_θ(h_n), diag(σ²_θ(h_n)))       stochastic log-odds per tree node
  p(x_n | ψ_n) = ∏_A Binomial(y_left(A); y_parent(A), σ(ψ_n(A)))   LTN

Data source: curatedMetagenomicData_output/ (no HMP-IBD files).
Tree source: metaphlan_tree.nwk (MetaPhlAn3 Newick).
"""

from .model import MrVILTN, GZH, LTNDecoderV1, LTNDecoderV2
from .tree  import (
    load_and_prune_tree,
    build_transform_matrices,
    ltn_log_likelihood,
)
from .train import LTNDataset, train, evaluate, save_outputs
from .sgld  import (
    SGLDOptimizer,
    train_v2,
    train_sgld_phase,
    ensemble_leaf_probs,
    save_checkpoint_v2,
)

__all__ = [
    "MrVILTN",
    "GZH",
    "LTNDecoderV1",
    "LTNDecoderV2",
    "load_and_prune_tree",
    "build_transform_matrices",
    "ltn_log_likelihood",
    "LTNDataset",
    "train",
    "evaluate",
    "save_outputs",
    "SGLDOptimizer",
    "train_v2",
    "train_sgld_phase",
    "ensemble_leaf_probs",
    "save_checkpoint_v2",
]

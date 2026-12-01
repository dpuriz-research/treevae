"""Decoder-free variants: z IS the likelihood's parameter vector.

``cfg["decoder"] = "none"`` removes the neural decoder from five families. The
latent is sized to the likelihood's parameter count, the covariate-free MLP
trunk becomes the identity, and each output head becomes a fixed link:

    dm_flat (DM)   alpha = exp(z),              z in R^K
    dm_tree (DTM)  a = sigmoid(z) nu, b = (1 - sigmoid(z)) nu, z in R^(K-1),
                   one learned concentration nu per node
    flat    (LN)   logits = z (+ eps),          z in R^K
    tree    (LTN)  node log-odds psi = z (+ eps), z in R^(K-1)
    pln     (PLN)  log rates = z + c0 (+ eps),  z in R^K

The u->z map, the prior on u and, for LN/LTN/PLN, the output residual eps ~
N(0, Sigma) are unchanged: they are the latent structure and the likelihood's
own covariance, not the decoder. So with ``unconditional_sn`` and a learned
Gaussian prior on u, LN/LTN/PLN reduce to the classical logistic-normal /
logistic-tree-normal / Poisson log-normal with mean and covariance fitted by
variational inference. ``c0`` is PLN's usual starting log-rate (the cohort's
mean log depth minus log K), held FIXED as a reparameterisation so the latent
starts on the data's scale; it is a buffer, not a parameter.

Applied by ``loader.build_vae`` after construction, so training and checkpoint
reload share it. PLN-Tree is excluded: its level-wise chain has no single
parameter vector to stand in for. Options that read the decoder trunk or put a
covariate into the output head are refused rather than silently changed.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

#: model_type -> which bundle dimension the latent must have
DECODER_FREE_TYPES = {"dm_flat": "K", "dm_tree": "n_nodes", "flat": "K",
                      "tree": "n_nodes", "pln": "K"}
#: DTM's per-node concentration starts here (a moderately dispersed Beta).
NU_INIT = 10.0


class _Offset(nn.Module):
    """z + a fixed constant (PLN's starting log-rate)."""

    def __init__(self, dim: int, value: float):
        super().__init__()
        self.register_buffer("offset", torch.full((dim,), float(value)))

    def forward(self, z):
        return z + self.offset


def decoder_free_dim(model_type: str, bundle: dict) -> int:
    """The latent dimension a decoder-free ``model_type`` needs on ``bundle``."""
    if model_type not in DECODER_FREE_TYPES:
        raise ValueError(f"decoder='none' is implemented for {sorted(DECODER_FREE_TYPES)}, "
                         f"not {model_type!r} (PLN-Tree's chain has no single parameter "
                         "vector to replace the decoder with)")
    return int(bundle[DECODER_FREE_TYPES[model_type]])


def make_decoder_free(model: nn.Module, model_type: str) -> nn.Module:
    """Turn a freshly built model into its decoder-free variant, in place."""
    refuse = {
        "zero_inflated": getattr(model, "zero_inflated", False),
        "poisson_depth": getattr(model, "total", None) is not None,
    }
    # The psi_*/logit_* head options belong to LTN/LN; DTM and DM inherit those
    # constructors but decode through their own conjugate heads.
    if model_type == "tree":
        refuse.update({
            "psi_hetero": getattr(model, "psi_hetero", False),
            "psi_eps_to_mlp": getattr(model, "psi_eps_to_mlp", False),
            "psi_cov_effect": getattr(model, "psi_cov_effect", None) is not None,
            "psi_dist != legacy": getattr(model, "psi_dist", "legacy") != "legacy"})
    if model_type == "flat":
        refuse.update({
            "logit_hetero": getattr(model, "logit_hetero", False),
            "logit_eps_to_mlp": getattr(model, "logit_eps_to_mlp", False),
            "logit_dist != legacy": getattr(model, "logit_dist", "legacy") != "legacy"})
    bad = [k for k, v in refuse.items() if v]
    if bad:
        raise ValueError(f"decoder='none' cannot be combined with {bad}: each reads the "
                         "decoder trunk or adds a covariate/neural map to the output head")
    model.dec = nn.Identity()
    if model_type == "tree":
        model.dec_psi = nn.Identity()
    elif model_type == "flat":
        model.dec_logits = nn.Identity()
    elif model_type == "pln":
        c0 = float(model.dec_phi.bias.detach().mean())
        model.dec_phi = _Offset(model.K, c0)
    elif model_type == "dm_flat":
        del model.dec_alpha
    elif model_type == "dm_tree":
        del model.dec_ab
        model.log_nu = nn.Parameter(torch.full((model.n_nodes,), math.log(NU_INIT)))
    else:  # decoder_free_dim already refused it; keep the guard local too
        raise ValueError(model_type)
    model.no_decoder = True
    return model

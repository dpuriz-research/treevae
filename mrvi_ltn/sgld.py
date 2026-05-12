"""
mrvi_ltn/sgld.py — SGLD-based posterior sampling for the LTN decoder.

Strategy
--------
Phase 1 (Adam warmup):   Train the full model with Adam to convergence.
                          Identical to train.train().

Phase 2 (SGLD decoder):  Freeze encoder (model.encoder, model.uz).
                          Apply SGLD to decoder (model.gzh, model.ltn_decoder).
                          After a burn-in period, collect one decoder snapshot
                          every `thinning` epochs.

The resulting chain approximates samples from the posterior
    p(θ_dec | X)  ∝  p(X | θ_dec, θ_enc)  p(θ_dec)
where θ_enc is held fixed at the Adam optimum.

Inference
---------
For each SGLD sample θ^(k), compute leaf probabilities p_leaf^(k) given h_n,
then average across k (Bayesian model averaging in probability space):
    p_leaf = (1/K) Σ_k  p_leaf^(k)

This marginalieses over decoder uncertainty rather than committing to a single
point estimate.

SGLD update rule (Welling & Teh, 2011)
---------------------------------------
    θ ← θ  −  (ε/2) · [(N/B)·∇_θ(-log p(X_batch|θ)) + λ·θ]
            +  N(0, ε) · noise

where ε = sgld_lr, N = dataset size, B = batch size, λ = weight_decay.
The (N/B) rescaling converts the minibatch gradient to full-data scale so
that ε has a dataset-size-independent interpretation.
"""

import copy
import logging
import math
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .model import MrVILTN
from .train import LTNDataset, train, save_outputs

log = logging.getLogger(__name__)


# ── SGLD Optimizer ────────────────────────────────────────────────────────────

class SGLDOptimizer(torch.optim.Optimizer):
    """
    Stochastic Gradient Langevin Dynamics.

    Step:
        g̃  = (n_data / batch_size) · p.grad  +  weight_decay · p
        p  ← p  −  (lr/2) · g̃  +  sqrt(lr · temperature) · N(0,I)

    Parameters
    ----------
    params        : parameters to sample (decoder params only)
    lr            : Langevin step size ε (keep small: 1e-6 – 1e-4)
    weight_decay  : Gaussian prior precision λ (regularises the chain)
    temperature   : noise scale T; T=1 → standard SGLD, T<1 → tighter chain
    n_data        : full dataset size N (for gradient rescaling)
    batch_size    : minibatch size B
    """

    def __init__(
        self,
        params,
        lr:           float = 1e-5,
        weight_decay: float = 1e-4,
        temperature:  float = 1.0,
        n_data:       int   = 1,
        batch_size:   int   = 256,
    ):
        defaults = dict(
            lr=lr, weight_decay=weight_decay, temperature=temperature,
            n_data=n_data, batch_size=batch_size,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr        = group["lr"]
            wd        = group["weight_decay"]
            T         = group["temperature"]
            rescale   = group["n_data"] / group["batch_size"]
            noise_std = math.sqrt(lr * T)

            for p in group["params"]:
                if p.grad is None:
                    continue
                # Full-data gradient approximation + prior gradient
                g = rescale * p.grad + wd * p
                # Langevin update
                p.add_(-0.5 * lr * g + noise_std * torch.randn_like(p))

        return loss


# ── Decoder parameter helpers ─────────────────────────────────────────────────

def _decoder_params(model: MrVILTN) -> List[torch.nn.Parameter]:
    """Parameters that SGLD should sample: gzh + ltn_decoder."""
    return list(model.gzh.parameters()) + list(model.ltn_decoder.parameters())


def _encoder_params(model: MrVILTN) -> List[torch.nn.Parameter]:
    """Parameters frozen during SGLD: encoder + uz."""
    return list(model.encoder.parameters()) + list(model.uz.parameters())


def _decoder_state(model: MrVILTN) -> dict:
    """Snapshot of the decoder sub-modules (gzh + ltn_decoder)."""
    return {
        "gzh":         copy.deepcopy(model.gzh.state_dict()),
        "ltn_decoder": copy.deepcopy(model.ltn_decoder.state_dict()),
    }


# ── Phase-2 SGLD training ─────────────────────────────────────────────────────

def train_sgld_phase(
    model:        MrVILTN,
    dataset:      LTNDataset,
    sgld_epochs:  int   = 200,
    sgld_lr:      float = 1e-5,
    weight_decay: float = 1e-4,
    temperature:  float = 1.0,
    burnin:       int   = 50,
    thinning:     int   = 5,
    batch_size:   int   = 256,
    device:       str   = "cpu",
    print_every:  int   = 20,
) -> List[dict]:
    """
    Run SGLD on the decoder (gzh + ltn_decoder) with the encoder frozen.

    Returns
    -------
    chain : list of decoder state snapshots collected after burn-in,
            one snapshot every `thinning` epochs.
            Each element is {"gzh": state_dict, "ltn_decoder": state_dict}.
    """
    model = model.to(device)

    # Freeze encoder
    for p in _encoder_params(model):
        p.requires_grad_(False)

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )

    sgld_opt = SGLDOptimizer(
        _decoder_params(model),
        lr=sgld_lr,
        weight_decay=weight_decay,
        temperature=temperature,
        n_data=len(dataset),
        batch_size=batch_size,
    )

    chain: List[dict] = []

    log.info(
        f"SGLD phase: {sgld_epochs} epochs, lr={sgld_lr}, T={temperature}, "
        f"burn-in={burnin}, thinning={thinning}"
    )

    for epoch in range(1, sgld_epochs + 1):
        model.train()
        sum_recon = 0.0
        n_seen = 0

        for batch in loader:
            x_rel, s_n, b_n, subj_n, age_cat = [t.to(device) for t in batch]

            out   = model(x_rel, s_n, b_n, subj_n, age_cat)
            # Only the reconstruction matters for decoder parameters;
            # KL is a function of the encoder and is not backpropagated
            # through decoder params.
            loss  = -out["recon"].mean()

            sgld_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(_decoder_params(model), 5.0)
            sgld_opt.step()

            sum_recon += loss.item() * x_rel.size(0)
            n_seen    += x_rel.size(0)

        if epoch > burnin and (epoch - burnin) % thinning == 0:
            snap = _decoder_state(model)
            chain.append(snap)

        if epoch % print_every == 0 or epoch == 1:
            in_chain = epoch > burnin and (epoch - burnin) % thinning == 0
            log.info(
                f"  SGLD epoch {epoch:4d}/{sgld_epochs} | "
                f"recon: {sum_recon / n_seen:.4f} | "
                f"chain size: {len(chain)}"
                + (" [collected]" if in_chain else "")
            )

    # Restore requires_grad so the model can be used normally afterwards
    for p in _encoder_params(model):
        p.requires_grad_(True)

    log.info(f"SGLD done. Chain size: {len(chain)} decoder samples.")
    return chain


# ── Full two-phase training ───────────────────────────────────────────────────

def train_v2(
    model:              MrVILTN,
    dataset:            LTNDataset,
    # Phase 1 — Adam
    warmup_epochs:      int   = 200,
    warmup_lr:          float = 2e-3,
    kl_warmup_epochs:   int   = 20,
    weight_decay_adam:  float = 1e-8,
    # Phase 2 — SGLD
    sgld_epochs:        int   = 200,
    sgld_lr:            float = 1e-5,
    sgld_weight_decay:  float = 1e-4,
    sgld_temperature:   float = 1.0,
    sgld_burnin:        int   = 50,
    sgld_thinning:      int   = 5,
    # Common
    batch_size:         int   = 256,
    device:             str   = "cpu",
    output_dir:         str   = "mrvi_ltn_v2_output/",
    print_every:        int   = 20,
) -> List[dict]:
    """
    Full V2 training pipeline.

    1. Adam warmup on all parameters.
    2. SGLD posterior sampling on the decoder.

    Returns the SGLD chain (list of decoder state dicts).
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ── Phase 1: Adam ─────────────────────────────────────────────────────────
    log.info(f"=== Phase 1: Adam warmup ({warmup_epochs} epochs) ===")
    train(
        model, dataset,
        n_epochs=warmup_epochs,
        lr=warmup_lr,
        kl_warmup_epochs=kl_warmup_epochs,
        weight_decay=weight_decay_adam,
        batch_size=batch_size,
        device=device,
        output_dir=output_dir,
        print_every=print_every,
    )

    # ── Phase 2: SGLD ─────────────────────────────────────────────────────────
    log.info(f"=== Phase 2: SGLD decoder sampling ({sgld_epochs} epochs) ===")
    chain = train_sgld_phase(
        model, dataset,
        sgld_epochs=sgld_epochs,
        sgld_lr=sgld_lr,
        weight_decay=sgld_weight_decay,
        temperature=sgld_temperature,
        burnin=sgld_burnin,
        thinning=sgld_thinning,
        batch_size=batch_size,
        device=device,
        print_every=print_every,
    )

    return chain


# ── Ensemble inference ────────────────────────────────────────────────────────

@torch.no_grad()
def ensemble_leaf_probs(
    model:      MrVILTN,
    chain:      List[dict],
    h_sub:      torch.Tensor,    # (N, L) — pre-computed h latents
    b_sub:      torch.Tensor,    # (N,)   — batch indices
    left_mat:   np.ndarray,      # (n_nodes, K_shared) float32
    right_mat:  np.ndarray,      # (n_nodes, K_shared) float32
    n_reads:    int = 10_000,
    rng:        Optional[np.random.Generator] = None,
    device:     str = "cpu",
) -> np.ndarray:
    """
    Draw one multinomial sample from the Bayesian model average:

        p_leaf = (1/K) Σ_k  softmax(tree_transform(ψ^(k)))

    where ψ^(k) ~ N(μ_θ^(k)(h), Σ_θ^(k)(h)) and θ^(k) is the k-th
    SGLD decoder snapshot.

    Returns
    -------
    X : (N, K_shared)  float32 — normalised count fractions
    """
    if rng is None:
        rng = np.random.default_rng(42)

    model.eval().to(device)
    h_sub = h_sub.to(device)
    b_sub = b_sub.to(device)
    N     = h_sub.shape[0]
    K     = left_mat.shape[1]

    p_leaf_sum = np.zeros((N, K), dtype=np.float64)

    for snap in chain:
        model.gzh.load_state_dict(snap["gzh"])
        model.ltn_decoder.load_state_dict(snap["ltn_decoder"])

        mu, U, log_d = model.ltn_decoder(h_sub, b_sub)
        r    = model.ltn_decoder.rank
        eps1 = torch.randn(N, r,       device=device)
        eps2 = torch.randn(N, mu.shape[1], device=device)
        psi  = (mu
                + (U @ eps1.unsqueeze(-1)).squeeze(-1)
                + (0.5 * log_d).exp() * eps2)

        psi_np     = psi.cpu().numpy()
        log_theta  = -np.logaddexp(0, -psi_np)    # log σ(ψ)
        log_1mt    = -np.logaddexp(0,  psi_np)    # log σ(-ψ)
        log_p      = log_theta @ left_mat + log_1mt @ right_mat
        p_k        = np.exp(log_p).astype(np.float64)
        p_k       /= p_k.sum(axis=1, keepdims=True).clip(min=1e-30)
        p_leaf_sum += p_k

    p_leaf_avg = p_leaf_sum / len(chain)
    p_leaf_avg = (p_leaf_avg / p_leaf_avg.sum(axis=1, keepdims=True).clip(min=1e-30))

    X = np.array(
        [rng.multinomial(n_reads, p_leaf_avg[i]).astype(np.float32)
         for i in range(N)],
        dtype=np.float32,
    ) / n_reads

    return X


# ── Save / load helpers ───────────────────────────────────────────────────────

def save_checkpoint_v2(
    model:      MrVILTN,
    chain:      List[dict],
    dataset:    LTNDataset,
    config:     dict,
    sgld_cfg:   dict,
    output_dir: str = "mrvi_ltn_v2_output/",
):
    """Save full model state + SGLD chain to output_dir/model.pt."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state":  model.cpu().state_dict(),
            "decoder_chain": chain,
            "config":       config,
            "sgld_config":  sgld_cfg,
            "n_chain":      len(chain),
        },
        Path(output_dir) / "model.pt",
    )
    log.info(f"Checkpoint saved ({len(chain)} decoder samples) → {output_dir}/model.pt")

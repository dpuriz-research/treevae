"""
mrvi_ltn/model.py — MrVI-LTN model.

Latent structure
----------------
  q(u_n | x_n, s_n)               FiLM encoder        s_n = disease label
  z_n = z_base + g(u_n, s_n, age_cat_n)               EncoderUZ (attention)
  h_n = z_n + g^{z→h}_θ(z_n, b_n)                    GZH       b_n = study batch
  ψ_n ~ N(μ_θ(h_n, b_n), Σ_θ(h_n))                   LTNDecoder
      μ(h_n, b_n) = W_h·h_n + W_b·emb(b_n)
      Σ(h_n) = U(h_n)·U(h_n)^T + diag(exp(d(h_n)))   low-rank + diagonal
  p(x_n | ψ_n) = ∏_A Binomial(y_left(A); y_parent(A), σ(ψ_n(A)))

ELBO = E_q[log p(x_n | ψ_n)] − KL(q(u_n | x_n) ‖ p_MoG(u_n))

KL on ψ is zero because q(ψ_n | z_n) = p(ψ_n | z_n) = N(μ_θ(h_n, b_n), Σ_θ(h_n))
by construction — both the variational posterior and the prior share the same
neural-network parameters conditioned on the same z_n and b_n.
"""

import math
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow importing from the project root (components.py lives there)
sys.path.insert(0, str(Path(__file__).parent.parent))
from components import Encoder, EncoderUZ, AttentionBlock, MoGPrior

from .tree import ltn_log_likelihood

_LOG2PI = math.log(2 * math.pi)


# ── GZH: g^{z→h} batch-correction network ────────────────────────────────────

class GZH(nn.Module):
    """
    Batch-correction residual: correction = GZH(z_n, b_n), so h_n = z_n + correction.

    Structurally identical to the attn_z_to_h sub-network inside components.Decoder,
    but exposed as a standalone module (no Dirichlet output head).
    """
    def __init__(
        self,
        L:             int,
        n_batches:     int,
        emb_dim:       int   = 16,
        outerprod_dim: int   = 8,
        n_channels:    int   = 2,
        n_heads:       int   = 2,
        n_hidden_mlp:  int   = 16,
        n_layers_mlp:  int   = 1,
        dropout_rate:  float = 0.03,
    ):
        super().__init__()
        self.batch_emb = nn.Embedding(n_batches, emb_dim)
        nn.init.normal_(self.batch_emb.weight, std=0.1)
        self.z_ln = nn.LayerNorm(L)
        self.b_ln = nn.LayerNorm(emb_dim)
        self.attn = AttentionBlock(
            query_dim=L, kv_dim=emb_dim, out_dim=L,
            outerprod_dim=outerprod_dim, n_channels=n_channels,
            n_heads=n_heads, n_hidden_mlp=n_hidden_mlp,
            n_layers_mlp=n_layers_mlp, dropout_rate=dropout_rate,
            stop_gradients_mlp=True,
        )

    def forward(self, z_n: torch.Tensor, b_n: torch.Tensor) -> torch.Tensor:
        """Returns the correction (B, L); caller computes h = z + correction."""
        b_ = self.b_ln(self.batch_emb(b_n))
        return self.attn(self.z_ln(z_n), b_)


# ── LTNDecoderV1: Fixed Covariance (simpler, recommended) ─────────────────────

class LTNDecoderV1(nn.Module):
    """
    MrVI-LTN v1: Fixed covariance matrix with sample-specific mean.

    Maps h_n ∈ ℝ^L to a multivariate normal on ψ ∈ ℝ^{n_nodes} with:

        μ(h_n) = W_h · h_n   (sample-specific, encodes disease + batch)

        Σ = U U^T + diag(exp(d))   (fixed, learned; cross-taxa correlations)

    The fixed covariance is shared across all samples, reducing parameters
    while still capturing correlation structure between taxa.

    Reparameterised sample (training):
        ψ = μ + U · ε₁ + exp(d/2) ⊙ ε₂,
        ε₁ ~ N(0, I_r),  ε₂ ~ N(0, I_{n_nodes})
    """
    def __init__(
        self,
        L:         int,
        n_nodes:   int,
        n_batches: int,
        rank:      int = 4,
        emb_dim:   int = 8,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.rank    = rank

        # Mean: linear map from h_n (sample-specific)
        self.mu_h = nn.Linear(L, n_nodes)

        # Fixed covariance: learnable low-rank + diagonal
        # U ∈ ℝ^{n_nodes × rank}  — factor loadings (shared across samples)
        self.U = nn.Parameter(torch.randn(n_nodes, rank) / math.sqrt(rank))
        # d ∈ ℝ^{n_nodes}  — log diagonal variances (shared across samples)
        self.log_d = nn.Parameter(torch.zeros(n_nodes))

        # Batch embedding kept for API compatibility but not used
        self.batch_emb = nn.Embedding(n_batches, emb_dim)
        nn.init.zeros_(self.batch_emb.weight)

    def forward(self, h_n: torch.Tensor, b_n: torch.Tensor) -> tuple:
        """
        Returns (mu, U, log_d):
          mu    : (B, n_nodes)          — sample-specific mean
          U     : (n_nodes, rank)       — fixed factor loadings (broadcast to batch)
          log_d : (n_nodes)             — fixed log diagonal variances (broadcast to batch)
        """
        B = h_n.shape[0]
        mu = self.mu_h(h_n)  # (B, n_nodes)

        # Broadcast fixed covariance to batch dimension for compatibility
        # with existing sampling code
        U_batch = self.U.unsqueeze(0).expand(B, -1, -1)  # (B, n_nodes, rank)
        log_d_batch = self.log_d.unsqueeze(0).expand(B, -1)  # (B, n_nodes)

        return mu, U_batch, log_d_batch


# ── LTNDecoderV2: Sample-Specific Covariance (flexible, potentially overfitting) ──

class LTNDecoderV2(nn.Module):
    """
    MrVI-LTN v2: Sample-specific covariance (flexible, recommended for SGLD-free use).

    Maps h_n ∈ ℝ^L and b_n ∈ {0,…,n_batches-1} to a multivariate normal on
    ψ ∈ ℝ^{n_nodes} with:

        μ(h_n) = W_h · h_n   (sample-specific)

        Σ(h_n) = U(h_n) U(h_n)^T + diag(exp(d(h_n)))   (sample-specific, flexible)

    Higher capacity than v1; each sample gets its own covariance structure.
    Risk of overfitting; not recommended with SGLD posterior sampling.
    Best suited for Adam-only training.

    Reparameterised sample (training):
        ψ = μ + U · ε₁ + exp(d/2) ⊙ ε₂,
        ε₁ ~ N(0, I_r),  ε₂ ~ N(0, I_{n_nodes})
    """
    def __init__(
        self,
        L:         int,
        n_nodes:   int,
        n_batches: int,
        rank:      int = 4,
        emb_dim:   int = 8,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.rank    = rank

        # Mean: linear map from h_n
        self.mu_h = nn.Linear(L, n_nodes)
        # Batch embedding kept for API compatibility but not used in mean
        self.batch_emb = nn.Embedding(n_batches, emb_dim)
        nn.init.zeros_(self.batch_emb.weight)

        # Low-rank covariance factor loadings  U ∈ ℝ^{n_nodes × rank}
        self.factor_head = nn.Linear(L, n_nodes * rank)
        # Diagonal log-variance  d ∈ ℝ^{n_nodes}
        self.log_d_head = nn.Linear(L, n_nodes)
        nn.init.zeros_(self.log_d_head.bias)

    def forward(self, h_n: torch.Tensor, b_n: torch.Tensor) -> tuple:
        """
        Returns (mu, U, log_d):
          mu    : (B, n_nodes)          — conditional mean
          U     : (B, n_nodes, rank)    — sample-specific factor loadings
          log_d : (B, n_nodes)          — sample-specific log diagonal variances
        """
        B = h_n.shape[0]
        mu    = self.mu_h(h_n)
        U     = self.factor_head(h_n).view(B, self.n_nodes, self.rank)
        log_d = self.log_d_head(h_n)
        return mu, U, log_d


# ── MrVILTN ──────────────────────────────────────────────────────────────────

class MrVILTN(nn.Module):
    """
    MrVI-LTN: MrVI latent structure with Logistic-Tree Normal likelihood.

    Parameters
    ----------
    K             : number of taxa (after tree pruning)
    n_nodes       : K − 1 interior tree nodes
    left_mask     : (n_nodes, K) float32 tensor — registered as buffer
    parent_mask   : (n_nodes, K) float32 tensor — registered as buffer
    L             : dimensionality of z (batch-corrected latent)
    L_u           : dimensionality of u (encoder output); defaults to L
    n_samples     : vocabulary size for s_n (disease label)
    n_batches     : vocabulary size for b_n (study/batch)
    n_age_cats    : vocabulary size for age_cat_n
    hidden_dim    : hidden dim of FiLM encoder layers
    emb_dim       : embedding dim for batch/sample embeddings
    n_heads       : attention heads in GZH and EncoderUZ
    scale_factor  : multiplier to convert relative abundance → pseudo-counts
    """

    def __init__(
        self,
        K:                int,
        n_nodes:          int,
        left_mask:        torch.Tensor,
        parent_mask:      torch.Tensor,
        L:                int            = 8,
        L_u:              Optional[int]  = 4,
        n_samples:        int            = 1,
        n_batches:        int            = 1,
        n_age_cats:       int            = 1,
        hidden_dim:       int            = 32,
        emb_dim:          int            = 8,
        n_heads:          int            = 2,
        scale_factor:     float          = 1e4,
        ltn_rank:         int            = 4,
        use_mog_prior:    bool           = False,
        n_mog_components: int            = 4,
        decoder_version:  int            = 1,
    ):
        super().__init__()
        self.scale_factor  = scale_factor
        self.use_mog_prior = use_mog_prior
        self.decoder_version = decoder_version
        L_u = L_u if L_u is not None else L

        self.encoder = Encoder(
            K, L_u, n_samples,
            hidden_dim=hidden_dim, n_layers=1,
        )
        self.uz = EncoderUZ(
            L, n_samples, L_u,
            n_age_cats=n_age_cats, emb_dim=emb_dim, n_heads=n_heads,
        )
        self.gzh = GZH(L, n_batches, emb_dim=emb_dim, n_heads=n_heads)

        # Choose decoder version: v1 (fixed cov, simpler, use with SGLD)
        #                         v2 (sample-specific cov, flexible, Adam-only)
        if decoder_version == 1:
            self.ltn_decoder = LTNDecoderV1(
                L, n_nodes, n_batches=n_batches, rank=ltn_rank, emb_dim=emb_dim
            )
        elif decoder_version == 2:
            self.ltn_decoder = LTNDecoderV2(
                L, n_nodes, n_batches=n_batches, rank=ltn_rank, emb_dim=emb_dim
            )
        else:
            raise ValueError(f"decoder_version must be 1 or 2, got {decoder_version}")

        if use_mog_prior:
            self.mog_prior = MoGPrior(L_u, K=n_mog_components)

        # Non-parameter buffers: move to device automatically with the model
        self.register_buffer("left_mask",   left_mask)
        self.register_buffer("parent_mask", parent_mask)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _reparameterise(
        self, mu: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        if self.training:
            return mu + torch.randn_like(scale) * scale
        return mu

    # ── forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        x_rel:     torch.Tensor,   # (B, K)  relative abundance [0, 1]
        s_n:       torch.Tensor,   # (B,)    disease label index
        b_n:       torch.Tensor,   # (B,)    batch (study) index
        subj_n:    torch.Tensor,   # (B,)    subject index
        age_cat_n: torch.Tensor,   # (B,)    age category index
    ) -> dict:
        # ── 1. Pseudo-count absolute abundance ────────────────────────────────
        # Detach so the rounding operation does not block gradient flow
        x_abs = (x_rel * self.scale_factor).round().detach()   # (B, K)

        # ── 2. Encode: q(u_n | x_rel, s_n) ──────────────────────────────────
        # Encoder internally applies log1p(x_rel)
        mu_u, scale_u = self.encoder(x_rel, s_n)               # (B, L_u) each
        u_n = self._reparameterise(mu_u, scale_u)              # (B, L_u)

        # ── 3. u → z via attention over sample / age embeddings ──────────────
        z_base, eps_n = self.uz(u_n, s_n, age_cat_n)
        z_n = z_base + eps_n                                    # (B, L)

        # ── 4. Batch correction: h_n = z_n + g^{z→h}_θ(z_n, b_n) ───────────
        h_n = z_n + self.gzh(z_n, b_n)                         # (B, L)

        # ── 5. LTN decoder: mean + low-rank-plus-diagonal covariance ─────────
        # mu    : (B, n_nodes)
        # U     : (B, n_nodes, rank)  — factor loadings for Σ = UU^T + diag(exp(d))
        # log_d : (B, n_nodes)        — log diagonal variances
        mu_psi, U_psi, log_d_psi = self.ltn_decoder(h_n, b_n)

        # ── 6. Sample ψ via reparameterisation; deterministic at eval ─────────
        # ψ = μ + U·ε₁ + exp(d/2)⊙ε₂,  ε₁~N(0,I_r), ε₂~N(0,I_{n_nodes})
        # Cov(ψ) = U U^T + diag(exp(d))  — non-diagonal
        if self.training:
            B = h_n.shape[0]
            eps1 = torch.randn(B, self.ltn_decoder.rank, device=h_n.device)   # (B, r)
            eps2 = torch.randn_like(mu_psi)                                    # (B, n_nodes)
            # (B, n_nodes, r) × (B, r, 1) → (B, n_nodes)
            factor_noise = (U_psi @ eps1.unsqueeze(-1)).squeeze(-1)
            diag_noise   = (0.5 * log_d_psi).exp() * eps2
            psi = mu_psi + factor_noise + diag_noise
        else:
            psi = mu_psi                                        # (B, n_nodes)

        # ── 7. LTN binomial log-likelihood ───────────────────────────────────
        recon = ltn_log_likelihood(
            x_abs, psi, self.left_mask, self.parent_mask
        )                                                       # (B,)

        # ── 8. KL: q(u | x) vs prior ─────────────────────────────────────────────
        if self.use_mog_prior:
            _LOG2PI = math.log(2 * math.pi)
            log_qu = -0.5 * (((u_n - mu_u) / scale_u).pow(2)
                             + 2.0 * scale_u.log() + _LOG2PI)
            log_pu = self.mog_prior.log_prob_subject_aware(u_n, subj_n)
            kl = (log_qu - log_pu).sum(dim=-1)
        else:
            kl = 0.5 * (mu_u.pow(2) + scale_u.pow(2) - 1.0 - 2.0 * scale_u.log()).sum(dim=-1)

        elbo = recon - kl
        return dict(
            elbo=elbo, recon=recon, kl=kl,
            z_n=z_n.detach(), h_n=h_n.detach(),
            mu_psi=mu_psi.detach(), psi=psi.detach(),
            U_psi=U_psi.detach(), log_d_psi=log_d_psi.detach(),
            eps_n=eps_n,   # EncoderUZ residual — used for zu_penalty in training
        )

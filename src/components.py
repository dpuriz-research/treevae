"""
components.py — Shared neural building blocks for all MrVI variants.

Exported
--------
ResnetBlock, MLP
ConditionalNormalization       — FiLM-style affine conditioning
AttentionBlock                 — outer-product token attention
Encoder                        — q(u | x, s)
EncoderUZ                      — u -> z  conditioned on disease
Decoder                        — p(x | z, b); returns (h_n, phi, v_n, logits)
MoGPrior                       — subject-aware mixture-of-Gaussians prior
dirichlet_multinomial_log_prob — DM log-likelihood (shared across DM/hurdle models)
negative_binomial_log_prob     — NB log-likelihood (shared across NB models)
masked_dirichlet_log_prob      — vectorised sub-Dirichlet log density
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ── ResnetBlock / MLP ─────────────────────────────────────────────────────────

class ResnetBlock(nn.Module):
    def __init__(self, d_in: int, n_out: int, n_hidden: int = 64,
                 activation=nn.GELU):
        super().__init__()
        self.fc1  = nn.Linear(d_in, n_hidden)
        self.ln1  = nn.LayerNorm(n_hidden)
        self.act  = activation()
        self.skip = nn.Linear(d_in, n_hidden) if d_in != n_hidden else nn.Identity()
        self.fc2  = nn.Linear(n_hidden, n_out)
        self.ln2  = nn.LayerNorm(n_out)

    def forward(self, x):
        h = self.act(self.ln1(self.fc1(x)))
        h = h + self.skip(x)
        return self.act(self.ln2(self.fc2(h)))


class MLP(nn.Module):
    def __init__(self, d_in: int, n_out: int, n_hidden: int = 16,
                 n_layers: int = 1, activation=nn.GELU):
        super().__init__()
        blocks, d = [], d_in
        for _ in range(n_layers):
            blocks.append(ResnetBlock(d, n_hidden, n_hidden=n_hidden,
                                      activation=activation))
            d = n_hidden
        self.blocks = nn.Sequential(*blocks)
        self.out    = nn.Linear(d, n_out)

    def forward(self, x):
        return self.out(self.blocks(x))


# ── ConditionalNormalization (FiLM) ───────────────────────────────────────────

class ConditionalNormalization(nn.Module):
    """Per-sample affine after LayerNorm, conditioned on a categorical index."""
    def __init__(self, n_features: int, n_conditions: int):
        super().__init__()
        self.norm  = nn.LayerNorm(n_features, elementwise_affine=False)
        self.gamma = nn.Embedding(n_conditions, n_features)
        self.beta  = nn.Embedding(n_conditions, n_features)
        nn.init.normal_(self.gamma.weight, mean=1.0, std=0.02)
        nn.init.zeros_(self.beta.weight)

    def forward(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.gamma(s) * self.norm(x) + self.beta(s)


# ── AttentionBlock ────────────────────────────────────────────────────────────

class AttentionBlock(nn.Module):
    """Outer-product token attention (MrVI source: _components.py:165-230)."""
    def __init__(self, query_dim: int, kv_dim: int, out_dim: int,
                 outerprod_dim: int = 8, n_channels: int = 2, n_heads: int = 2,
                 dropout_rate: float = 0.0, n_hidden_mlp: int = 16,
                 n_layers_mlp: int = 1, stop_gradients_mlp: bool = False,
                 activation=nn.GELU):
        super().__init__()
        self.outerprod_dim      = outerprod_dim
        self.n_channels         = n_channels
        self.n_heads            = n_heads
        self.qkv_features       = n_channels * n_heads
        self.stop_gradients_mlp = stop_gradients_mlp

        self.q_proj  = nn.Linear(query_dim, outerprod_dim, bias=False)
        self.kv_proj = nn.Linear(kv_dim,    outerprod_dim, bias=False)
        self.W_q = nn.Linear(1, self.qkv_features, bias=True)
        self.W_k = nn.Linear(1, self.qkv_features, bias=True)
        self.W_v = nn.Linear(1, self.qkv_features, bias=True)
        self.W_o = nn.Linear(self.qkv_features, n_channels, bias=True)
        self.attn_dropout = nn.Dropout(dropout_rate)
        self.scale        = math.sqrt(n_channels)

        self.mlp_eps = MLP(outerprod_dim * n_channels, outerprod_dim,
                           n_hidden=n_hidden_mlp, n_layers=1,
                           activation=activation)
        self.mlp_out = MLP(query_dim + outerprod_dim, out_dim,
                           n_hidden=n_hidden_mlp, n_layers=n_layers_mlp,
                           activation=activation)

        for m in [self.q_proj, self.kv_proj,
                  self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(m.weight)

    def _attend(self, q_tokens, kv_tokens):
        N, S, _ = q_tokens.shape
        H, C    = self.n_heads, self.n_channels
        Q = self.W_q(q_tokens).view(N, S, H, C).transpose(1, 2)
        K = self.W_k(kv_tokens).view(N, S, H, C).transpose(1, 2)
        V = self.W_v(kv_tokens).view(N, S, H, C).transpose(1, 2)
        w = self.attn_dropout(
            F.softmax(torch.matmul(Q, K.transpose(-2, -1)) / self.scale, dim=-1))
        out = torch.matmul(w, V).transpose(1, 2).contiguous()
        return self.W_o(out.view(N, S, H * C))

    def forward(self, query_embed: torch.Tensor,
                kv_embed: torch.Tensor) -> torch.Tensor:
        has_mc = query_embed.dim() == 3
        if has_mc:
            B, M, _ = query_embed.shape
            q_in  = query_embed.reshape(B * M, -1)
            kv_in = kv_embed.reshape(B * M, -1)
        else:
            q_in, kv_in = query_embed, kv_embed

        q_for_mlp = q_in.detach() if self.stop_gradients_mlp else q_in
        q_tokens  = self.q_proj(q_for_mlp).unsqueeze(-1)
        kv_tokens = self.kv_proj(kv_in).unsqueeze(-1)

        eps = self._attend(q_tokens, kv_tokens)
        eps = eps.reshape(eps.shape[0], self.outerprod_dim * self.n_channels)
        out = self.mlp_out(torch.cat([q_in, self.mlp_eps(eps)], dim=-1))

        return out.reshape(B, M, -1) if has_mc else out


# ── Encoder  q(u_n | x_n, s_n) ───────────────────────────────────────────────

class Encoder(nn.Module):
    """
    FiLM-conditioned encoder: q(u | x, s_n, b_n).

    Architecture (per hidden layer):
        Dense → FiLM(s_n) → FiLM(b_n) → GELU
    Then: + sample_emb(s_n) + batch_emb(b_n)  →  ResnetBlock head  →  (mu, scale)

    Conditioning on both disease label s_n and batch b_n lets the encoder
    separate technical batch variation from biological signal before producing u_n.
    """
    def __init__(self, G: int, L_u: int, n_samples: int, n_batches: int = 1,
                 hidden_dim: int = 64, n_layers: int = 2, head_layers: int = 1):
        super().__init__()
        self.cond_layers = nn.ModuleList()
        d = G
        for _ in range(n_layers):
            self.cond_layers.append(nn.ModuleDict({
                "dense": nn.Linear(d, hidden_dim),
                "cn_s":  ConditionalNormalization(hidden_dim, n_samples),
                "cn_b":  ConditionalNormalization(hidden_dim, n_batches),
            }))
            d = hidden_dim
        self.act        = nn.GELU()
        self.sample_emb = nn.Embedding(n_samples, hidden_dim)
        nn.init.normal_(self.sample_emb.weight, std=0.1)
        self.batch_emb  = nn.Embedding(n_batches, hidden_dim)
        nn.init.normal_(self.batch_emb.weight, std=0.1)
        self.head = nn.Sequential(*[
            ResnetBlock(hidden_dim, hidden_dim, n_hidden=hidden_dim)
            for _ in range(head_layers)
        ])
        self.mu_head    = nn.Linear(hidden_dim, L_u)
        self.scale_head = nn.Linear(hidden_dim, L_u)

    def forward(self, x_n: torch.Tensor, s: torch.Tensor, b: torch.Tensor) -> tuple:
        h = torch.log1p(x_n)
        for layer in self.cond_layers:
            h = layer["dense"](h)
            h = layer["cn_s"](h, s)
            h = layer["cn_b"](h, b)
            h = self.act(h)
        h     = h + self.sample_emb(s) + self.batch_emb(b)
        h     = self.head(h)
        mu    = self.mu_head(h)
        scale = F.softplus(self.scale_head(h)) + 1e-3
        return mu, scale


# ── EncoderUZ  (g_theta^{u->z}) ──────────────────────────────────────────────

class EncoderUZ(nn.Module):
    """
    u -> z conditioned on disease label s_n.
    """
    def __init__(self, L: int, n_samples: int, L_u: Optional[int] = None,
                 emb_dim: int = 16, outerprod_dim: int = 8,
                 n_channels: int = 2, n_heads: int = 2, n_hidden_mlp: int = 16,
                 n_layers_mlp: int = 1, dropout_rate: float = 0.03,
                 n_age_cats: int = 0):
        super().__init__()
        self.L             = L
        self.L_u           = L_u if L_u is not None else L
        self.different_dim = self.L_u != L

        self.sample_emb = nn.Embedding(n_samples, emb_dim)
        nn.init.normal_(self.sample_emb.weight, std=0.1)
        self.age_emb = nn.Embedding(n_age_cats, emb_dim) if n_age_cats > 0 else None
        if self.age_emb is not None:
            nn.init.normal_(self.age_emb.weight, std=0.1)
        self.u_ln  = nn.LayerNorm(self.L_u)
        self.kv_ln = nn.LayerNorm(emb_dim)

        self.attn = AttentionBlock(
            query_dim=self.L_u, kv_dim=emb_dim, out_dim=L,
            outerprod_dim=outerprod_dim, n_channels=n_channels,
            n_heads=n_heads, n_hidden_mlp=n_hidden_mlp,
            n_layers_mlp=n_layers_mlp, dropout_rate=dropout_rate,
        )
        if self.different_dim:
            self.u_to_z_base = nn.Linear(self.L_u, L)

    def forward(self, u: torch.Tensor, s: torch.Tensor,
                age_cat: Optional[torch.Tensor] = None):
        kv = self.sample_emb(s)
        # if self.age_emb is not None and age_cat is not None:
        #     kv = kv + self.age_emb(age_cat)
        kv       = self.kv_ln(kv)
        residual = self.attn(self.u_ln(u), kv)
        z_base   = self.u_to_z_base(u) if self.different_dim else u
        return z_base, residual


# ── Decoder  p(x_n | z_n, b_n) ───────────────────────────────────────────────

class Decoder(nn.Module):
    """
    v_n    = z_n + g_phi(z_n, b_n)      batch-corrected latent
    logits = A_zh(v_n)                   pre-softmax scores  (B, G)
    h_n    = softmax(logits)             compositional mean
    phi    = exp(log_phi)                scalar Dirichlet precision

    Returns: (h_n, phi, v_n, logits)
    Callers that do not need logits or v_n use `_` to discard them.
    """
    def __init__(self, G: int, L: int, n_batches: int,
                 emb_dim: int = 16, outerprod_dim: int = 8,
                 n_channels: int = 2, n_heads: int = 2,
                 n_hidden_mlp: int = 16, n_layers_mlp: int = 1,
                 dropout_rate: float = 0.03,
                 log_phi_init: float = math.log(100.0)):
        super().__init__()
        self.batch_emb = nn.Embedding(n_batches, emb_dim)
        nn.init.normal_(self.batch_emb.weight, std=0.1)
        self.z_ln = nn.LayerNorm(L)
        self.b_ln = nn.LayerNorm(emb_dim)

        self.attn_z_to_h = AttentionBlock(
            query_dim=L, kv_dim=emb_dim, out_dim=L,
            outerprod_dim=outerprod_dim, n_channels=n_channels,
            n_heads=n_heads, n_hidden_mlp=n_hidden_mlp,
            n_layers_mlp=n_layers_mlp, dropout_rate=dropout_rate,
            stop_gradients_mlp=True,
        )
        self.A_zh    = nn.Linear(L, G, bias=True)
        self.log_phi = nn.Parameter(torch.tensor(log_phi_init))

    def forward(self, z_n: torch.Tensor, b_n: torch.Tensor):
        b_   = self.b_ln(self.batch_emb(b_n))
        v_n  = z_n + self.attn_z_to_h(self.z_ln(z_n), b_)
        logits = self.A_zh(v_n)
        h_n  = F.softmax(logits, dim=-1)
        return h_n, self.log_phi.exp(), v_n, logits


# ── FiLMDecoder ──────────────────────────────────────────────────────────────

class FiLMDecoder(nn.Module):
    """
    FiLM batch-corrected decoder.  Same interface as Decoder.

    v_n = z_n + γ(b_n) ⊙ LayerNorm(z_n) + β(b_n)
    γ, β are per-batch embeddings initialised to 1 / 0.
    """
    def __init__(self, G: int, L: int, n_batches: int,
                 emb_dim: int = 16, n_heads: int = 2,
                 log_phi_init: float = math.log(100.0), **_):
        super().__init__()
        self.ln    = nn.LayerNorm(L)
        self.gamma = nn.Embedding(n_batches, L)
        self.beta  = nn.Embedding(n_batches, L)
        nn.init.ones_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)
        self.A_zh    = nn.Linear(L, G, bias=True)
        self.log_phi = nn.Parameter(torch.tensor(log_phi_init))

    def forward(self, z_n: torch.Tensor, b_n: torch.Tensor):
        v_n    = z_n + self.gamma(b_n) * self.ln(z_n) + self.beta(b_n)
        logits = self.A_zh(v_n)
        return F.softmax(logits, dim=-1), self.log_phi.exp(), v_n, logits


# ── LinearDecoder ─────────────────────────────────────────────────────────────

class LinearDecoder(nn.Module):
    """
    Linear batch-corrected decoder.  Same interface as Decoder.

    v_n = z_n + W_b · emb(b_n)   (additive batch offset, no normalisation)
    """
    def __init__(self, G: int, L: int, n_batches: int,
                 emb_dim: int = 16, n_heads: int = 2,
                 log_phi_init: float = math.log(100.0), **_):
        super().__init__()
        self.batch_emb = nn.Embedding(n_batches, emb_dim)
        nn.init.normal_(self.batch_emb.weight, std=0.1)
        self.proj_b  = nn.Linear(emb_dim, L, bias=False)
        self.A_zh    = nn.Linear(L, G, bias=True)
        self.log_phi = nn.Parameter(torch.tensor(log_phi_init))

    def forward(self, z_n: torch.Tensor, b_n: torch.Tensor):
        v_n    = z_n + self.proj_b(self.batch_emb(b_n))
        logits = self.A_zh(v_n)
        return F.softmax(logits, dim=-1), self.log_phi.exp(), v_n, logits


# ── StandardCrossAttnDecoder ──────────────────────────────────────────────────

class StandardCrossAttnDecoder(nn.Module):
    """
    Single-head standard cross-attention decoder.  Same interface as Decoder.

    Each of the L z-dimensions is a query token attending to the batch embedding.
    """
    def __init__(self, G: int, L: int, n_batches: int,
                 emb_dim: int = 16, n_heads: int = 2,
                 log_phi_init: float = math.log(100.0), **_):
        super().__init__()
        d_head = 16
        self.batch_emb = nn.Embedding(n_batches, emb_dim)
        nn.init.normal_(self.batch_emb.weight, std=0.1)
        self.z_ln   = nn.LayerNorm(L)
        self.b_ln   = nn.LayerNorm(emb_dim)
        self.q_proj = nn.Linear(1,      d_head, bias=False)
        self.k_proj = nn.Linear(emb_dim, d_head, bias=False)
        self.v_proj = nn.Linear(emb_dim, d_head, bias=False)
        self.out    = nn.Linear(L * d_head, L)
        self.scale  = d_head ** -0.5
        self.A_zh    = nn.Linear(L, G, bias=True)
        self.log_phi = nn.Parameter(torch.tensor(log_phi_init))
        for m in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_uniform_(m.weight)

    def forward(self, z_n: torch.Tensor, b_n: torch.Tensor):
        B   = z_n.shape[0]
        e_b = self.b_ln(self.batch_emb(b_n))         # (B, emb_dim)
        q   = self.q_proj(self.z_ln(z_n).unsqueeze(-1))  # (B, L, d_head)
        k   = self.k_proj(e_b).unsqueeze(1)           # (B, 1, d_head)
        v   = self.v_proj(e_b).unsqueeze(1)           # (B, 1, d_head)
        w   = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        corr = torch.matmul(w, v).reshape(B, -1)      # (B, L·d_head)
        v_n  = z_n + self.out(corr)
        logits = self.A_zh(v_n)
        return F.softmax(logits, dim=-1), self.log_phi.exp(), v_n, logits


class MHAttnDecoder(nn.Module):
    """
    Multi-head version of StandardCrossAttnDecoder + stacked self-attention.

    Same scaled dot-product cross-attention as xattn1 but with n_heads
    parallel heads, followed by n_sa_layers of multi-head self-attention
    over the L z-token sequence to allow z-dimensions to interact.

    Does NOT use the outer-product attention from the MrVI paper.
    """
    def __init__(self, G: int, L: int, n_batches: int,
                 emb_dim: int = 16, n_heads: int = 4, d_head: int = 8,
                 n_sa_layers: int = 1,
                 log_phi_init: float = math.log(100.0), **_):
        super().__init__()
        d = n_heads * d_head
        self.n_heads = n_heads
        self.d_head  = d_head
        self.d       = d
        self.scale   = d_head ** -0.5

        self.batch_emb = nn.Embedding(n_batches, emb_dim)
        nn.init.normal_(self.batch_emb.weight, std=0.1)
        self.z_ln = nn.LayerNorm(L)
        self.b_ln = nn.LayerNorm(emb_dim)

        # Multi-head cross-attention: z-tokens (L of them, scalar) → batch emb
        self.q_proj = nn.Linear(1,       d, bias=False)
        self.k_proj = nn.Linear(emb_dim, d, bias=False)
        self.v_proj = nn.Linear(emb_dim, d, bias=False)

        # Stacked multi-head self-attention over the L token sequence
        self.sa_layers = nn.ModuleList([
            nn.MultiheadAttention(d, n_heads, batch_first=True, bias=False)
            for _ in range(n_sa_layers)
        ])
        self.sa_norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_sa_layers)])

        # Concat L tokens × d → project back to L
        self.out = nn.Linear(L * d, L)

        self.A_zh    = nn.Linear(L, G, bias=True)
        self.log_phi = nn.Parameter(torch.tensor(log_phi_init))
        for m in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_uniform_(m.weight)

    def forward(self, z_n: torch.Tensor, b_n: torch.Tensor):
        B, L = z_n.shape
        H, dh = self.n_heads, self.d_head
        e_b = self.b_ln(self.batch_emb(b_n))                           # (B, emb_dim)

        # Multi-head cross-attention (q over L tokens, kv from single emb)
        q = self.q_proj(self.z_ln(z_n).unsqueeze(-1))                  # (B, L, d)
        q = q.view(B, L, H, dh).transpose(1, 2)                        # (B, H, L, dh)
        k = self.k_proj(e_b).view(B, H, dh).unsqueeze(2)               # (B, H, 1, dh)
        v = self.v_proj(e_b).view(B, H, dh).unsqueeze(2)               # (B, H, 1, dh)
        w   = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (w @ v).transpose(1, 2).contiguous().view(B, L, self.d)  # (B, L, d)

        # Stacked self-attention (lets z-dimensions talk to each other)
        for sa, ln in zip(self.sa_layers, self.sa_norms):
            attn_out, _ = sa(out, out, out, need_weights=False)
            out = ln(out + attn_out)

        v_n = z_n + self.out(out.reshape(B, -1))                       # (B, L)
        logits = self.A_zh(v_n)
        return F.softmax(logits, dim=-1), self.log_phi.exp(), v_n, logits


# ── Decoder factory ───────────────────────────────────────────────────────────

def make_decoder(dec_type: str, G: int, L: int, n_batches: int,
                 emb_dim: int = 16, n_heads: int = 2,
                 log_phi_init: float = math.log(100.0)) -> nn.Module:
    """
    Instantiate a decoder by name.  All variants share the same forward
    signature: (z_n, b_n) → (h_n, phi, v_n, logits).

    dec_type choices
    ----------------
    "attention"  Decoder                outer-product multi-head attention (default)
    "film"       FiLMDecoder             FiLM scale/shift per batch
    "linear"     LinearDecoder           linear additive batch offset
    "xattn1"     StandardCrossAttnDecoder  single-head standard cross-attention
    "mhattn"     MHAttnDecoder           multi-head xattn + stacked self-attention
    """
    kwargs = dict(G=G, L=L, n_batches=n_batches, emb_dim=emb_dim,
                  n_heads=n_heads, log_phi_init=log_phi_init)
    if dec_type == "film":   return FiLMDecoder(**kwargs)
    if dec_type == "linear": return LinearDecoder(**kwargs)
    if dec_type == "xattn1": return StandardCrossAttnDecoder(**kwargs)
    if dec_type == "mhattn": return MHAttnDecoder(**kwargs)
    return Decoder(**kwargs)


# ── LightweightUZ ─────────────────────────────────────────────────────────────

class LightweightUZ(nn.Module):
    """
    Linear u→z mapping conditioned on disease label s_n.

    Splits the projection into two independent linear maps:
        z_n    = W_u @ u_n + W_s @ e_s(n) + bias
        z_base = W_u @ u_n + bias          (sample-unaware component)
        eps_n  = W_s @ e_s(n)              (sample-specific delta)

    Lower capacity than cross-attention EncoderUZ; suitable for small-N
    microbiome cohorts where attention is over-parameterised.  Sample
    embeddings are L2-regularised via embedding_penalty() to prevent
    per-sample overfitting.
    """

    def __init__(
        self,
        L:           int,
        n_samples:   int,
        L_u:         int,
        emb_dim:     int   = 8,
        delta_reg:   float = 0.01,
    ):
        super().__init__()
        self.delta_reg  = delta_reg
        self.sample_emb = nn.Embedding(n_samples, emb_dim)
        self.proj_u     = nn.Linear(L_u, L, bias=True)
        self.proj_s     = nn.Linear(emb_dim, L, bias=False)

    def forward(self, u_n: torch.Tensor, s_n: torch.Tensor,
                age_cat: Optional[torch.Tensor] = None):
        e_s    = self.sample_emb(s_n)
        z_base = self.proj_u(u_n)
        eps_n  = self.proj_s(e_s)
        return z_base, eps_n

    def embedding_penalty(self) -> torch.Tensor:
        return self.delta_reg * self.sample_emb.weight.pow(2).sum()


# ── FiLMUZ ────────────────────────────────────────────────────────────────────

class FiLMUZ(nn.Module):
    """
    FiLM-conditioned u→z mapping.

    z_base = W_u · u_n                               (label-independent)
    eps_n  = γ(s_n) ⊙ LayerNorm(z_base) + β(s_n)   (FiLM residual)
    z_n    = z_base + eps_n

    γ and β are learned per-label embeddings, initialised to 1 / 0 so the
    model starts as a pure linear mapping and the FiLM shift emerges during
    training.
    """
    def __init__(self, L: int, n_samples: int, L_u: int,
                 emb_dim: int = 8, **_):
        super().__init__()
        self.ln    = nn.LayerNorm(L)
        self.gamma = nn.Embedding(n_samples, L)
        self.beta  = nn.Embedding(n_samples, L)
        nn.init.ones_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)
        self._diff = L_u != L
        if self._diff:
            self.u_to_z_base = nn.Linear(L_u, L)

    def forward(self, u: torch.Tensor, s: torch.Tensor,
                age_cat: Optional[torch.Tensor] = None):
        z_base = self.u_to_z_base(u) if self._diff else u
        eps_n  = self.gamma(s) * self.ln(z_base) + self.beta(s)
        return z_base, eps_n


# ── MLPUZ ─────────────────────────────────────────────────────────────────────

class MLPUZ(nn.Module):
    """
    MLP u→z mapping conditioned on disease label s_n.

    z_base = W_u · u_n                                  (label-independent)
    eps_n  = MLP([z_base ; e_s(s_n)])                   (non-linear residual)
    z_n    = z_base + eps_n

    A strictly more expressive sibling of FiLMUZ / LightweightUZ: the label
    embedding is concatenated with z_base and passed through a small ResNet-MLP,
    so the per-label shift can depend non-linearly on u.  The output layer is
    zero-initialised so training starts as a pure linear mapping (z = z_base),
    matching the warm-start behaviour of the FiLM/linear variants.
    """
    def __init__(self, L: int, n_samples: int, L_u: int,
                 emb_dim: int = 8, n_hidden: int = 32, n_layers: int = 1, **_):
        super().__init__()
        self.sample_emb = nn.Embedding(n_samples, emb_dim)
        nn.init.normal_(self.sample_emb.weight, std=0.1)
        self._diff = L_u != L
        if self._diff:
            self.u_to_z_base = nn.Linear(L_u, L)
        self.mlp = MLP(L + emb_dim, L, n_hidden=n_hidden, n_layers=n_layers)
        nn.init.zeros_(self.mlp.out.weight)              # start as pure linear
        nn.init.zeros_(self.mlp.out.bias)

    def forward(self, u: torch.Tensor, s: torch.Tensor,
                age_cat: Optional[torch.Tensor] = None):
        z_base = self.u_to_z_base(u) if self._diff else u
        eps_n  = self.mlp(torch.cat([z_base, self.sample_emb(s)], dim=-1))
        return z_base, eps_n


# ── StandardCrossAttnUZ ───────────────────────────────────────────────────────

class StandardCrossAttnUZ(nn.Module):
    """
    Single-head standard scaled dot-product cross-attention u→z.

    u_n is reshaped to L_u query tokens of dimension 1; the sample
    embedding e(s_n) serves as the single key / value context token.
    Each query attends to the context, and the L_u attended outputs are
    concatenated and projected to L dimensions.

    This is a lighter alternative to the outer-product AttentionBlock used
    in EncoderUZ — same cross-attention semantics, half the parameters.
    """
    def __init__(self, L: int, n_samples: int, L_u: int,
                 emb_dim: int = 8, d_head: int = 16, **_):
        super().__init__()
        self.sample_emb = nn.Embedding(n_samples, emb_dim)
        nn.init.normal_(self.sample_emb.weight, std=0.1)
        self.u_ln   = nn.LayerNorm(L_u)
        self.s_ln   = nn.LayerNorm(emb_dim)
        self.q_proj = nn.Linear(1,      d_head, bias=False)  # per u-token
        self.k_proj = nn.Linear(emb_dim, d_head, bias=False)
        self.v_proj = nn.Linear(emb_dim, d_head, bias=False)
        self.out    = nn.Linear(L_u * d_head, L)
        self.scale  = d_head ** -0.5
        self._diff  = L_u != L
        if self._diff:
            self.u_to_z_base = nn.Linear(L_u, L)
        for m in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_uniform_(m.weight)

    def forward(self, u: torch.Tensor, s: torch.Tensor,
                age_cat: Optional[torch.Tensor] = None):
        B   = u.shape[0]
        e_s = self.s_ln(self.sample_emb(s))         # (B, emb_dim)
        u_n = self.u_ln(u)                           # (B, L_u)

        q = self.q_proj(u_n.unsqueeze(-1))           # (B, L_u, d_head)
        k = self.k_proj(e_s).unsqueeze(1)            # (B,  1,  d_head)
        v = self.v_proj(e_s).unsqueeze(1)            # (B,  1,  d_head)

        w   = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(w, v).reshape(B, -1)      # (B, L_u * d_head)
        eps_n  = self.out(out)                       # (B, L)
        z_base = self.u_to_z_base(u) if self._diff else u
        return z_base, eps_n


class MHAttnUZ(nn.Module):
    """
    Multi-head version of StandardCrossAttnUZ + stacked self-attention.

    Same scaled dot-product cross-attention as xattn1 but with n_heads
    parallel heads, followed by n_sa_layers of multi-head self-attention
    over the L_u u-token sequence.

    Does NOT use the outer-product attention from the MrVI paper.
    """
    def __init__(self, L: int, n_samples: int, L_u: int,
                 emb_dim: int = 8, n_heads: int = 4, d_head: int = 8,
                 n_sa_layers: int = 1, **_):
        super().__init__()
        d = n_heads * d_head
        self.n_heads = n_heads
        self.d_head  = d_head
        self.d       = d
        self.scale   = d_head ** -0.5

        self.sample_emb = nn.Embedding(n_samples, emb_dim)
        nn.init.normal_(self.sample_emb.weight, std=0.1)
        self.u_ln = nn.LayerNorm(L_u)
        self.s_ln = nn.LayerNorm(emb_dim)

        # Multi-head cross-attention
        self.q_proj = nn.Linear(1,       d, bias=False)
        self.k_proj = nn.Linear(emb_dim, d, bias=False)
        self.v_proj = nn.Linear(emb_dim, d, bias=False)

        # Stacked self-attention over L_u u-tokens
        self.sa_layers = nn.ModuleList([
            nn.MultiheadAttention(d, n_heads, batch_first=True, bias=False)
            for _ in range(n_sa_layers)
        ])
        self.sa_norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_sa_layers)])

        self.out    = nn.Linear(L_u * d, L)
        self._diff  = L_u != L
        if self._diff:
            self.u_to_z_base = nn.Linear(L_u, L)
        for m in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_uniform_(m.weight)

    def forward(self, u: torch.Tensor, s: torch.Tensor,
                age_cat: Optional[torch.Tensor] = None):
        B, L_u = u.shape
        H, dh = self.n_heads, self.d_head
        e_s = self.s_ln(self.sample_emb(s))                           # (B, emb_dim)
        u_n = self.u_ln(u)                                             # (B, L_u)

        # Multi-head cross-attention
        q = self.q_proj(u_n.unsqueeze(-1))                             # (B, L_u, d)
        q = q.view(B, L_u, H, dh).transpose(1, 2)                      # (B, H, L_u, dh)
        k = self.k_proj(e_s).view(B, H, dh).unsqueeze(2)               # (B, H, 1, dh)
        v = self.v_proj(e_s).view(B, H, dh).unsqueeze(2)               # (B, H, 1, dh)
        w   = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (w @ v).transpose(1, 2).contiguous().view(B, L_u, self.d)  # (B, L_u, d)

        # Stacked self-attention over u-tokens
        for sa, ln in zip(self.sa_layers, self.sa_norms):
            attn_out, _ = sa(out, out, out, need_weights=False)
            out = ln(out + attn_out)

        eps_n  = self.out(out.reshape(B, -1))                          # (B, L)
        z_base = self.u_to_z_base(u) if self._diff else u
        return z_base, eps_n


# ── UZ factory ────────────────────────────────────────────────────────────────

def make_uz(uz_type: str, L: int, n_samples: int, L_u: int,
            emb_dim: int = 8, n_heads: int = 2,
            n_age_cats: int = 0) -> nn.Module:
    """
    Instantiate a u→z encoder by name.

    uz_type choices
    ---------------
    "attention"  EncoderUZ       outer-product multi-head cross-attention (default)
    "linear"     LightweightUZ   linear projection + sample embedding
    "film"       FiLMUZ          FiLM conditioning on label embedding
    "mlp"        MLPUZ           ResNet-MLP on [z_base ; label embedding]
    "xattn1"     StandardCrossAttnUZ  single-head standard cross-attention
    "mhattn"     MHAttnUZ        multi-head xattn + stacked self-attention
    """
    if uz_type == "linear":
        return LightweightUZ(L, n_samples, L_u, emb_dim=emb_dim)
    if uz_type == "film":
        return FiLMUZ(L, n_samples, L_u, emb_dim=emb_dim)
    if uz_type == "mlp":
        return MLPUZ(L, n_samples, L_u, emb_dim=emb_dim)
    if uz_type == "xattn1":
        return StandardCrossAttnUZ(L, n_samples, L_u, emb_dim=emb_dim)
    if uz_type == "mhattn":
        return MHAttnUZ(L, n_samples, L_u, emb_dim=emb_dim)
    # default: outer-product multi-head attention
    return EncoderUZ(L, n_samples, L_u,
                     emb_dim=emb_dim, n_heads=n_heads,
                     n_age_cats=n_age_cats)


# ── MoE subject encoder ───────────────────────────────────────────────────────

def moe_sample_u(
    mu:      torch.Tensor,   # (B, L_u) per-observation encoder mean
    scale:   torch.Tensor,   # (B, L_u) per-observation encoder scale
    subj_n:  torch.Tensor,   # (B,)     subject index
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Mixture-of-Experts subject encoder for longitudinal observations.

    Sampling: during training, one expert (observation) is chosen uniformly at
              random per subject via random-permutation scatter; u_j is sampled
              once from that expert's posterior and broadcast to every observation
              of that subject.  At eval, the mean of expert means is used (no noise).

    KL:       standard per-observation KL — matches the original MrVI ELBO,
              which sums KL contributions over all experts (observations) and
              normalises by N.  MoE only affects how u_n is sampled, not the KL.

    Returns
    -------
    u_n         : (B, L_u)  — u for every observation; identical within a subject
    kl_obs      : (B,)      — per-observation KL (caller does .mean())
    recon_weight: (B,)      — 1/T_j_batch per observation; multiply recon by this
                              before .mean() to prevent gradient amplification when
                              T_j_batch > 1 subjects share the same u_n.
    """
    B, L   = mu.shape
    n_subj = int(subj_n.max().item()) + 1

    # ── Subject batch-counts and reconstruction weights ────────────────────────
    subj_cnt = mu.new_zeros(n_subj)
    subj_cnt.scatter_add_(0, subj_n, torch.ones(B, device=mu.device))
    # recon_weight[n] = 1 / T_j_batch[subj_n[n]]: prevents gradient
    # amplification when multiple observations from the same subject share u_n.
    recon_weight = (1.0 / subj_cnt[subj_n])   # (B,)

    # ── KL: per-observation (matches the original MrVI ELBO; experts summed) ──
    kl_obs = 0.5 * (mu.pow(2) + scale.pow(2) - 1.0 - 2.0 * scale.log()).sum(-1)

    # ── Sample u: one per subject ──────────────────────────────────────────────
    if training:
        # Random permutation; last-write-wins scatter = uniform expert selection
        perm      = torch.randperm(B, device=mu.device)
        s_idx     = subj_n[perm].unsqueeze(1).expand(-1, L)
        exp_mu    = mu.new_zeros(n_subj, L)
        exp_scale = scale.new_zeros(n_subj, L)
        exp_mu.scatter_(0, s_idx, mu[perm])
        exp_scale.scatter_(0, s_idx, scale[perm])
        subj_u = exp_mu + torch.randn_like(exp_scale) * exp_scale
    else:
        # Eval: mean of expert means, deterministic
        exp_mu = mu.new_zeros(n_subj, L)
        exp_mu.scatter_add_(0, subj_n.unsqueeze(1).expand(-1, L), mu)
        subj_u = exp_mu / subj_cnt.clamp(min=1).unsqueeze(1)

    return subj_u[subj_n], kl_obs, recon_weight   # (B, L), (B,), (B,)


# ── MoGPrior ──────────────────────────────────────────────────────────────────

class MoGPrior(nn.Module):
    """
    Dimension-factored MoG prior (MrVI source: _module.py:281-295).

    log_prob               — standard per-sample MoG log prob
    log_prob_subject_aware — ties longitudinal observations from the same
                             subject to the same mixture component via
                             within-batch scatter-average of component
                             posteriors (zero extra parameters).
    """
    def __init__(self, L_u: int, K: int = 15):
        super().__init__()
        self.log_weights = nn.Parameter(torch.zeros(K))
        self.means       = nn.Parameter(torch.randn(L_u, K) * 0.1)
        self.log_scales  = nn.Parameter(torch.zeros(L_u, K))

    def _log_comp_per_dim(self, u: torch.Tensor) -> torch.Tensor:
        """(B, L_u) -> (B, L_u, K)  per-dimension per-component log prob."""
        scales = self.log_scales.exp() + 1e-4
        return (
            -0.5 * ((u.unsqueeze(-1) - self.means.unsqueeze(0)) /
                    scales.unsqueeze(0)).pow(2)
            - scales.unsqueeze(0).log()
            - 0.5 * math.log(2 * math.pi)
        )

    def log_prob(self, u: torch.Tensor) -> torch.Tensor:
        """Standard per-sample MoG log prob.  Returns (B, L_u)."""
        log_pi = self.log_weights - torch.logsumexp(self.log_weights, dim=0)
        return torch.logsumexp(log_pi + self._log_comp_per_dim(u), dim=-1)

    def log_prob_subject_aware(self, u: torch.Tensor,
                               subj_n: torch.Tensor) -> torch.Tensor:
        """
        Subject-aware MoG log prob.  Returns (B, L_u).

        For each subject j, the K mixture weights are the softmax of the
        *average* per-component log-posteriors across all observations of j
        in this batch.  Pulls longitudinal timepoints toward the same
        component without any subject embedding table (zero extra params).
        """
        log_pi  = self.log_weights - torch.logsumexp(self.log_weights, dim=0)
        lcd     = self._log_comp_per_dim(u)       # (B, L_u, K)
        unnorm  = log_pi + lcd.sum(dim=1)          # (B, K)

        B, K    = unnorm.shape
        n_subj  = int(subj_n.max().item()) + 1
        s_idx   = subj_n.unsqueeze(1).expand(-1, K)

        subj_sum = torch.zeros(n_subj, K, dtype=unnorm.dtype, device=unnorm.device)
        subj_cnt = torch.zeros(n_subj, 1, dtype=unnorm.dtype, device=unnorm.device)
        subj_sum.scatter_add_(0, s_idx, unnorm)
        subj_cnt.scatter_add_(0, subj_n.unsqueeze(1),
                              torch.ones(B, 1, dtype=unnorm.dtype,
                                         device=unnorm.device))

        subj_avg = subj_sum / subj_cnt.clamp(min=1)
        log_w_j  = subj_avg - torch.logsumexp(subj_avg, dim=-1, keepdim=True)
        log_w_n  = log_w_j[subj_n]                # (B, K)

        return torch.logsumexp(log_w_n.unsqueeze(1) + lcd, dim=-1)  # (B, L_u)


# ── Likelihood functions ──────────────────────────────────────────────────────

def dirichlet_multinomial_log_prob(
    counts: torch.Tensor,
    alpha:  torch.Tensor,
    eps:    float = 1e-8,
) -> torch.Tensor:
    """
    Dirichlet-Multinomial log probability.

    counts : (..., K)  integer counts; each row sums to total N
    alpha  : (..., K)  concentration parameters (must be > 0)
    Returns: (...,)    scalar per sample
    """
    counts = counts.float().clamp(min=0)
    alpha  = alpha.float().clamp(min=eps)
    alpha0 = alpha.sum(dim=-1)
    total  = counts.sum(dim=-1)
    return (
        torch.lgamma(total + 1)
        - torch.lgamma(counts + 1).sum(dim=-1)
        + torch.lgamma(alpha0)
        - torch.lgamma(total + alpha0)
        + torch.lgamma(counts + alpha).sum(dim=-1)
        - torch.lgamma(alpha).sum(dim=-1)
    )


def negative_binomial_log_prob(
    counts: torch.Tensor,
    mu:     torch.Tensor,
    r:      torch.Tensor,
    eps:    float = 1e-8,
) -> torch.Tensor:
    """
    Negative Binomial log probability summed over genes.

    counts : (..., G)  pseudo-count integers (from round(x_norm * N))
    mu     : (..., G)  NB mean (= N * h_ng)
    r      : (..., G) or (G,)  per-gene (or per-sample-per-gene) inverse dispersion
    Returns: (...,)    scalar per sample
    """
    counts = counts.float().clamp(min=0)
    mu     = mu.clamp(min=eps)
    r      = r.clamp(min=eps)
    return (
        torch.lgamma(counts + r)
        - torch.lgamma(r)
        - torch.lgamma(counts + 1)
        + r * (r.log() - (r + mu).log())
        + counts * (mu.log() - (r + mu).log())
    ).sum(dim=-1)


# ── Masked sub-Dirichlet log-prob ─────────────────────────────────────────────

def masked_dirichlet_log_prob(
    x_norm: torch.Tensor,
    alpha:  torch.Tensor,
    mask:   torch.Tensor,
    eps:    float = 1e-8,
) -> torch.Tensor:
    """
    Log-density of a Dirichlet restricted to the observed support S_n.

    x_norm : (B, G) renormalized over S_n
    alpha  : (B, G) concentrations (must be > 0; clamp before calling)
    mask   : (B, G) float, 1 where g in S_n
    Returns: (B,)
    """
    alpha_m  = (alpha * mask).sum(dim=-1).clamp(min=1e-6)
    log_norm = (torch.lgamma(alpha_m)
                - (torch.lgamma(alpha.clamp(min=1e-6)) * mask).sum(dim=-1))
    log_kern = ((alpha - 1.0) * torch.log(x_norm.clamp(min=eps)) * mask).sum(dim=-1)
    return log_norm + log_kern

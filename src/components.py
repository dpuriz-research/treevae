"""
components.py — Shared neural building blocks for all MrVI variants.

Active exports are the shared MLP/FiLM blocks, the u→z conditioner family, and
the two zero-inflation likelihood helpers used by TreeRatioVAE/LN/DTM. Retired
decoder, flat-DM, PLN, and legacy subject-prior helpers are preserved under
``archive/legacy_20260823_model_prune/snapshots/src/components.py``.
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

        eps_n = γ(s_n) ⊙ LayerNorm(W_u · u_n) + β(s_n)
        z_n   = z_base + eps_n

    ``W_u`` (``u_proj``) is a LEARNED linear projection of u_n, applied to the
    LayerNorm input only. ``z_base`` stays u_n whenever the two latents share a
    dimension, which is what keeps this model's z = u + eps conditioning
    contract intact -- the projection buys the FiLM residual an extra degree of
    freedom without changing what z is.

    CHANGED 2026-09-08. The docstring previously claimed ``z_base = W_u · u_n``,
    but ``u_to_z_base`` was only constructed when ``L_u != L``. u and z share a
    dimension throughout this project, so in every run that has ever been
    trained here that branch was dead and the LayerNorm saw u_n RAW -- there was
    no projection at all. ``u_proj`` is now always built, so the code matches
    the model as written up.

    ``u_proj=False`` reproduces the old behaviour exactly and exists for
    checkpoint reload: a run trained before this change has no ``u_proj.*``
    weights, and ``loader._uz_flags_from_state_dict`` detects that and passes it,
    the same mechanism ``psi_explicit_effects`` uses.

    ``u_proj`` is IDENTITY-initialised, so a fresh model starts exactly where the
    old one did and the projection has to earn any departure from it. γ and β
    start at 1 / 0.
    """
    def __init__(self, L: int, n_samples: int, L_u: int,
                 emb_dim: int = 8, u_proj: bool = True, **_):
        super().__init__()
        self.ln    = nn.LayerNorm(L)
        self.gamma = nn.Embedding(n_samples, L)
        self.beta  = nn.Embedding(n_samples, L)
        nn.init.ones_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)
        self._diff = L_u != L
        if self._diff:
            self.u_to_z_base = nn.Linear(L_u, L)
        self.use_u_proj = bool(u_proj)
        if self.use_u_proj:
            self.u_proj = nn.Linear(L_u, L)
            # Identity start: with L_u == L this makes LayerNorm(W_u u) ==
            # LayerNorm(u) at step 0, so the new parameter is a strict addition
            # rather than a different initial model.
            with torch.no_grad():
                if L_u == L:
                    self.u_proj.weight.copy_(torch.eye(L))
                else:
                    nn.init.xavier_uniform_(self.u_proj.weight)
                self.u_proj.bias.zero_()

    def forward(self, u: torch.Tensor, s: torch.Tensor,
                age_cat: Optional[torch.Tensor] = None):
        z_base = self.u_to_z_base(u) if self._diff else u
        # The projection feeds the FiLM path ONLY -- z_base is untouched, so
        # z = u + eps still holds.
        h = self.u_proj(u) if self.use_u_proj else z_base
        eps_n = self.gamma(s) * self.ln(h) + self.beta(s)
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
    Single-head scaled dot-product cross-attention u→z.

    u_n is reshaped to L_u query tokens of dimension 1; the covariate (batch)
    embedding supplies ``n_ctx`` key/value context tokens.  Each query attends
    over that context, and the L_u attended outputs are concatenated and
    projected to L dimensions.

    ``n_ctx`` MUST BE > 1.  With a single context token the softmax is taken over
    one element and is therefore identically 1, so the attended output collapses
    to ``v_proj(e_s)`` for every query — the module degenerates into a plain
    additive per-covariate embedding whose output does not depend on u at all.
    That was the original implementation, and it was measurably degenerate:
    holding s fixed and varying u gave std(eps) = 0 exactly.  Several learned
    context tokens per covariate level make the attention weights a genuine
    function of the query, which is the entire point of using attention here.
    ``tests/test_uz_modules.py`` asserts the non-degeneracy.
    """
    def __init__(self, L: int, n_samples: int, L_u: int,
                 emb_dim: int = 8, d_head: int = 16, n_ctx: int = 4, **_):
        super().__init__()
        if n_ctx < 2:
            raise ValueError("n_ctx must be >= 2; a single context token makes the "
                             "softmax identically 1 and the attention degenerate.")
        self.n_ctx, self.emb_dim = n_ctx, emb_dim
        # n_ctx context tokens per covariate level, stored as one flat embedding
        self.sample_emb = nn.Embedding(n_samples, n_ctx * emb_dim)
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

    def _context(self, s: torch.Tensor) -> torch.Tensor:
        """(B, n_ctx, emb_dim) context tokens for the covariate level s."""
        return self.s_ln(self.sample_emb(s).view(-1, self.n_ctx, self.emb_dim))

    def forward(self, u: torch.Tensor, s: torch.Tensor,
                age_cat: Optional[torch.Tensor] = None):
        B   = u.shape[0]
        e_s = self._context(s)                       # (B, n_ctx, emb_dim)
        u_n = self.u_ln(u)                           # (B, L_u)

        q = self.q_proj(u_n.unsqueeze(-1))           # (B, L_u,  d_head)
        k = self.k_proj(e_s)                         # (B, n_ctx, d_head)
        v = self.v_proj(e_s)                         # (B, n_ctx, d_head)

        # (B, L_u, n_ctx): now a real, query-dependent attention distribution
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

    ``n_ctx`` MUST BE > 1, for the same reason as ``StandardCrossAttnUZ`` — with
    one context token the cross-attention softmax is identically 1 and every
    query gets the same value vector, which the downstream self-attention cannot
    undo (it would be attending over L_u identical tokens). The result is an
    eps that does not depend on u at all.

    Does NOT use the outer-product attention from the MrVI paper.
    """
    def __init__(self, L: int, n_samples: int, L_u: int,
                 emb_dim: int = 8, n_heads: int = 4, d_head: int = 8,
                 n_sa_layers: int = 1, n_ctx: int = 4, **_):
        super().__init__()
        if n_ctx < 2:
            raise ValueError("n_ctx must be >= 2; a single context token makes the "
                             "cross-attention softmax identically 1 and eps "
                             "independent of u.")
        d = n_heads * d_head
        self.n_heads = n_heads
        self.d_head  = d_head
        self.d       = d
        self.scale   = d_head ** -0.5
        self.n_ctx, self.emb_dim = n_ctx, emb_dim

        self.sample_emb = nn.Embedding(n_samples, n_ctx * emb_dim)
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
        H, dh, C = self.n_heads, self.d_head, self.n_ctx
        e_s = self.s_ln(self.sample_emb(s).view(B, C, self.emb_dim))   # (B, C, emb_dim)
        u_n = self.u_ln(u)                                             # (B, L_u)

        # Multi-head cross-attention over C context tokens
        q = self.q_proj(u_n.unsqueeze(-1))                             # (B, L_u, d)
        q = q.view(B, L_u, H, dh).transpose(1, 2)                      # (B, H, L_u, dh)
        k = self.k_proj(e_s).view(B, C, H, dh).transpose(1, 2)         # (B, H, C, dh)
        v = self.v_proj(e_s).view(B, C, H, dh).transpose(1, 2)         # (B, H, C, dh)
        # (B, H, L_u, C): a real, query-dependent attention distribution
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
            n_age_cats: int = 0, uz_kwargs: dict = None) -> nn.Module:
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

    ``uz_kwargs`` forwards extra constructor knobs: n_ctx / d_head (and
    mhattn's own n_heads / n_sa_layers) for xattn1 and mhattn, and ``u_proj``
    for film. Every one of those classes accepts and ignores unrecognised keys
    via **_, so a key meant for one is harmless to the others.
    """
    uz_kwargs = uz_kwargs or {}
    if uz_type == "linear":
        return LightweightUZ(L, n_samples, L_u, emb_dim=emb_dim)
    if uz_type == "film":
        # uz_kwargs reaches film too (2026-09-08): it carries ``u_proj``, which
        # the checkpoint-reload path sets to False for runs trained before the
        # learned projection existed. Without this forwarding that flag was
        # silently dropped and such a checkpoint could not be rebuilt.
        return FiLMUZ(L, n_samples, L_u, emb_dim=emb_dim, **uz_kwargs)
    if uz_type == "mlp":
        return MLPUZ(L, n_samples, L_u, emb_dim=emb_dim)
    if uz_type == "xattn1":
        return StandardCrossAttnUZ(L, n_samples, L_u, emb_dim=emb_dim, **uz_kwargs)
    if uz_type == "mhattn":
        return MHAttnUZ(L, n_samples, L_u, emb_dim=emb_dim, **uz_kwargs)
    # default: outer-product multi-head attention
    return EncoderUZ(L, n_samples, L_u,
                     emb_dim=emb_dim, n_heads=n_heads,
                     n_age_cats=n_age_cats)


# ── Likelihood functions ──────────────────────────────────────────────────────

def zero_inflated_presence_log_prob(
    counts:      torch.Tensor,
    props:       torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    """
    Legacy taxon-wise zero-inflation auxiliary term.

    For each taxon k, pi_k = sigmoid(gate_logits_k) is a batch-conditioned
    zero-inflation probability (the _ZeroInflationGate parameterization shared
    across every model in this repo). Given the model's own implied composition
    ``props`` (already computed by every model for generation) and depth
    N = counts.sum(-1), the marginal count is approximately Binomial(N, props_k)
    (the standard multinomial-marginal-is-Binomial fact), so:

      log P(x_k=0) = logaddexp( log(pi_k), log(1-pi_k) + N*log(1-props_k) )
      log P(x_k>0) = log(1-pi_k)

    The x_k>0 branch deliberately omits an abundance term: "how much" is already
    scored by the model's own joint/tree-structured reconstruction likelihood.
    Consequently this is a useful *legacy auxiliary* score, but not a coherent
    joint likelihood when it is added to that reconstruction term: the base
    model already scores zero counts and this term uses taxon marginals. New LTN
    ZI runs should use :func:`masked_composition_log_prob`, which exactly
    marginalises the same mask-and-renormalise sampler used at generation.

    counts      : (B, K) observed counts
    props       : (B, K) the model's own implied composition (sums to 1 per row)
    gate_logits : (B, K) zero-inflation logits
    Returns     : (B,) log-likelihood (higher is better; negate for an NLL loss)

    N*log(1-props_k) is gradient-clamped at -30: its raw gradient w.r.t. props_k
    is N/(1-props_k), UNBOUNDED as props_k -> 1 -- with N up to count_depth
    (~1e5), a model whose decoder saturates a proportion near 1 (seen in
    practice for TreeDMVAE, whose props are derived via an extra
    logit(Beta-mean) -> tree_ratio_to_proportions step that compounds
    saturation across tree levels far more than a direct decoder head) produces
    gradient magnitudes in the 1e5-1e13 range and destabilises the WHOLE model
    (observed: encoder posterior collapse, kl_u -> 0, within ~75 epochs). The
    existing props.clamp(max=1-1e-8) only prevents literal -inf/NaN, not this;
    clamping the log-space TERM (not props itself) removes the runaway
    gradient while leaving the value unchanged in the only regime that matters
    -- beyond -30, log_pi already dominates logaddexp regardless, so the
    zero-inflation gate's own "structural zero" explanation wins either way.
    """
    presence  = counts > 0
    n         = counts.sum(dim=-1, keepdim=True)
    log_pi    = F.logsigmoid(gate_logits)
    log_1m_pi = F.logsigmoid(-gate_logits)
    log_1m_p  = torch.log1p(-props.clamp(max=1.0 - 1e-8))
    base_zero_term = (n * log_1m_p).clamp(min=-30.0)
    log_p_zero    = torch.logaddexp(log_pi, log_1m_pi + base_zero_term)
    log_p_nonzero = log_1m_pi
    return torch.where(presence, log_p_nonzero, log_p_zero).sum(dim=-1)


def masked_composition_log_prob(
    counts: torch.Tensor,
    props: torch.Tensor,
    gate_logits: torch.Tensor,
    max_states: int = 65_536,
) -> torch.Tensor:
    """Exact likelihood of a composition with a sample-specific support mask.

    This is the coherent counterpart to generation by ``Bernoulli`` taxon
    survival followed by renormalisation.  Let ``m_k ~ Bernoulli(q_k)`` where
    ``q_k = sigmoid(-gate_logits_k)`` is the probability that taxon ``k`` is
    available, condition on ``m`` containing at least one taxon, and draw the
    counts from the composition ``props * m / sum(props * m)``.  For an observed
    count vector, masks excluding an observed-positive taxon have probability
    zero.  We enumerate the remaining masks exactly and marginalise them:

      log p(x) = log sum_{m: m >= 1[x>0]} p(m | m != 0) p(x | props, m).

    The returned multinomial log-probability intentionally omits the count
    coefficient, exactly like :func:`treevae.tree.ltn_log_likelihood`; it is
    constant with respect to every model parameter.  Thus it can *replace*, not
    be added to, the ordinary LTN reconstruction term.

    Enumeration is practical for the 16-taxon playground: a sample with ``r``
    observed taxa needs only ``2**(K-r)`` states.  Refuse larger state spaces
    rather than silently switching to a biased or high-variance estimator.
    """
    if counts.ndim != 2 or props.shape != counts.shape:
        raise ValueError("counts and props must both have shape (batch, taxa)")
    if gate_logits.shape != counts.shape:
        raise ValueError("gate_logits must have shape (batch, taxa)")
    if max_states < 1:
        raise ValueError("max_states must be positive")

    log_alive = F.logsigmoid(-gate_logits)
    log_dead = F.logsigmoid(gate_logits)
    result = []
    for x, p, la, ld in zip(counts, props, log_alive, log_dead):
        observed = x > 0
        # A zero-depth sample has no compositional information. It is not
        # expected in the count-normalised cohorts, but keeping this branch
        # makes the function total and avoids conditioning on an empty support.
        if not bool(observed.any()):
            result.append(x.new_zeros(()))
            continue

        zero_idx = (~observed).nonzero(as_tuple=False).squeeze(-1)
        n_states = 1 << int(zero_idx.numel())
        if n_states > max_states:
            raise ValueError(
                "exact masked-composition marginalisation needs "
                f"{n_states:,} mask states for one sample (limit={max_states:,}). "
                "Use fewer taxa or increase zi_max_states deliberately; no "
                "approximate gate likelihood is substituted silently.")

        code = torch.arange(n_states, device=x.device, dtype=torch.long)
        bits = torch.arange(zero_idx.numel(), device=x.device, dtype=torch.long)
        free_alive = ((code[:, None] >> bits) & 1).to(dtype=p.dtype)
        mask = torch.zeros(n_states, x.numel(), device=x.device, dtype=p.dtype)
        mask[:, observed] = 1.0
        mask[:, zero_idx] = free_alive

        # All enumerated masks include the observed-positive taxa and therefore
        # have non-empty support. Normalise the *gate distribution* by P(m != 0)
        # to match generation, which resamples an all-dead draw.
        log_mask = (mask * la + (1.0 - mask) * ld).sum(dim=-1)
        log_all_dead = ld.sum()
        log_nonempty = torch.log(-torch.expm1(log_all_dead))

        masked_props = p.unsqueeze(0) * mask
        masked_props = masked_props / masked_props.sum(dim=-1, keepdim=True)
        log_abund = (x.unsqueeze(0) * masked_props.clamp_min(1e-30).log()).sum(dim=-1)
        result.append(torch.logsumexp(log_mask + log_abund, dim=0) - log_nonempty)
    return torch.stack(result)

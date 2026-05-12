"""
components.py — Shared neural building blocks for all MrVI variants.

Exported
--------
ResnetBlock, MLP
ConditionalNormalization  — FiLM-style affine conditioning
AttentionBlock            — outer-product token attention
Encoder                   — q(u | x, s)
EncoderUZ                 — u -> z  conditioned on disease + age_category
Decoder                   — p(x | z, b); returns (h_n, phi, v_n, logits)
MoGPrior                  — subject-aware mixture-of-Gaussians prior
masked_dirichlet_log_prob — vectorised sub-Dirichlet log density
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
    """FiLM-conditioned encoder.  s_n = disease label (counterfactual axis)."""
    def __init__(self, G: int, L_u: int, n_samples: int,
                 hidden_dim: int = 64, n_layers: int = 2, head_layers: int = 1):
        super().__init__()
        self.cond_layers = nn.ModuleList()
        d = G
        for _ in range(n_layers):
            self.cond_layers.append(nn.ModuleDict({
                "dense": nn.Linear(d, hidden_dim),
                "cn":    ConditionalNormalization(hidden_dim, n_samples),
            }))
            d = hidden_dim
        self.act        = nn.GELU()
        self.sample_emb = nn.Embedding(n_samples, hidden_dim)
        nn.init.normal_(self.sample_emb.weight, std=0.1)
        self.head = nn.Sequential(*[
            ResnetBlock(hidden_dim, hidden_dim, n_hidden=hidden_dim)
            for _ in range(head_layers)
        ])
        self.mu_head    = nn.Linear(hidden_dim, L_u)
        self.scale_head = nn.Linear(hidden_dim, L_u)

    def forward(self, x_n: torch.Tensor, s: torch.Tensor):
        h = torch.log1p(x_n)
        for layer in self.cond_layers:
            h = layer["dense"](h)
            h = layer["cn"](h, s)
            h = self.act(h)
        h     = h + self.sample_emb(s)
        h     = self.head(h)
        mu    = self.mu_head(h)
        scale = F.softplus(self.scale_head(h)) + 1e-3
        return mu, scale


# ── EncoderUZ  (g_theta^{u->z}) ──────────────────────────────────────────────

class EncoderUZ(nn.Module):
    """
    u -> z conditioned on disease label s_n and age_category.
    Both embeddings are summed then layer-normed as the attention kv.
    """
    def __init__(self, L: int, n_samples: int, L_u: Optional[int] = None,
                 n_age_cats: int = 1, emb_dim: int = 16, outerprod_dim: int = 8,
                 n_channels: int = 2, n_heads: int = 2, n_hidden_mlp: int = 16,
                 n_layers_mlp: int = 1, dropout_rate: float = 0.03):
        super().__init__()
        self.L             = L
        self.L_u           = L_u if L_u is not None else L
        self.different_dim = self.L_u != L

        self.sample_emb  = nn.Embedding(n_samples,  emb_dim)
        self.age_cat_emb = nn.Embedding(n_age_cats, emb_dim)
        nn.init.normal_(self.sample_emb.weight,  std=0.1)
        nn.init.normal_(self.age_cat_emb.weight, std=0.1)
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
                age_cat: torch.Tensor):
        kv       = self.kv_ln(self.sample_emb(s) + self.age_cat_emb(age_cat))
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

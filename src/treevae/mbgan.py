"""
treevae/mbgan.py — MB-GAN baseline (batch-conditional WGAN-GP).

A non-tree, non-VAE generative baseline for the tree-vs-non-tree comparison,
adapted from MB-GAN (Rong et al., 2021, "MB-GAN: Microbiome Simulation via
Generative Adversarial Network"), which trains a Wasserstein GAN to emulate
microbiome relative-abundance vectors.

This implementation is **batch-conditional** so it slots into the same per-batch
generation + evaluation as `TreeRatioVAE` / `FlatVAE`:

  Generator  G(z, b): noise z ~ N(0, I) + batch embedding → logits → softmax = p
  Critic     D(x, b): CLR(p) + batch embedding → scalar score
  Objective  WGAN with gradient penalty (Gulrajani et al., 2017), λ_gp = 10

The critic operates in centred-log-ratio (CLR) space (the standard compositional
geometry); the gradient penalty is taken on CLR interpolates.  `generate(...)`
matches the VAE interface (returns proportions, optionally Multinomial counts),
so the fidelity suite treats all three models identically.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from components import MLP
from .tree import sample_counts


def _clr(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Centred log-ratio of a simplex batch (eps-clamped for zeros)."""
    logp = torch.log(p.clamp_min(eps))
    return logp - logp.mean(dim=-1, keepdim=True)


class _Generator(nn.Module):
    def __init__(self, K, n_batches, noise_dim, emb_dim, hidden, n_layers):
        super().__init__()
        self.noise_dim = noise_dim
        self.emb = nn.Embedding(n_batches, emb_dim)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.net = MLP(noise_dim + emb_dim, K, n_hidden=hidden, n_layers=n_layers)

    def forward(self, z, b):
        h = torch.cat([z, self.emb(b)], dim=-1)
        return F.softmax(self.net(h), dim=-1)          # proportions on the simplex


class _Critic(nn.Module):
    def __init__(self, K, n_batches, emb_dim, hidden, n_layers):
        super().__init__()
        self.emb = nn.Embedding(n_batches, emb_dim)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.net = MLP(K + emb_dim, 1, n_hidden=hidden, n_layers=n_layers)

    def forward(self, x_clr, b):
        h = torch.cat([x_clr, self.emb(b)], dim=-1)
        return self.net(h).squeeze(-1)                 # (B,) Wasserstein score


class MBGAN(nn.Module):
    """Batch-conditional WGAN-GP over CLR-space microbiome compositions."""

    def __init__(self, K, n_batches, noise_dim=32, emb_dim=16, hidden=128,
                 n_layers=2, count_depth=100_000, gp_lambda=10.0, n_critic=5):
        super().__init__()
        self.K, self.n_batches = K, n_batches
        self.noise_dim   = noise_dim
        self.count_depth = count_depth
        self.gp_lambda   = gp_lambda
        self.n_critic    = n_critic
        self.G = _Generator(K, n_batches, noise_dim, emb_dim, hidden, n_layers)
        self.D = _Critic(K, n_batches, emb_dim, hidden, n_layers)

    # ── WGAN-GP losses ─────────────────────────────────────────────────────────
    def _gradient_penalty(self, real_clr, fake_clr, b):
        eps = torch.rand(real_clr.shape[0], 1, device=real_clr.device)
        inter = (eps * real_clr + (1 - eps) * fake_clr).requires_grad_(True)
        score = self.D(inter, b)
        grad = torch.autograd.grad(
            outputs=score, inputs=inter,
            grad_outputs=torch.ones_like(score),
            create_graph=True, retain_graph=True)[0]
        return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()

    def critic_loss(self, real_props, b):
        real_clr = _clr(real_props)
        z = torch.randn(real_props.shape[0], self.noise_dim, device=real_props.device)
        fake_clr = _clr(self.G(z, b)).detach()
        d_real = self.D(real_clr, b).mean()
        d_fake = self.D(fake_clr, b).mean()
        gp = self._gradient_penalty(real_clr, fake_clr, b)
        loss = d_fake - d_real + self.gp_lambda * gp
        return loss, {"d_real": d_real.detach(), "d_fake": d_fake.detach(),
                      "gp": gp.detach(), "w_est": (d_real - d_fake).detach()}

    def generator_loss(self, b):
        z = torch.randn(b.shape[0], self.noise_dim, device=b.device)
        fake_clr = _clr(self.G(z, b))
        return -self.D(fake_clr, b).mean()

    # ── generation (matches TreeRatioVAE / FlatVAE) ─────────────────────────────
    @torch.no_grad()
    def generate(self, batch_id, n, mode="prior", vamp_counts=None, vamp_b=None,
                 return_counts=False, depth=None, apply_gate=True, re_mode="mean"):
        """Generate ``n`` samples conditioned on ``batch_id``.

        ``mode``/``apply_gate``/``re_mode`` are accepted for interface parity with
        the VAEs but unused (a GAN has no encoder/VAMP or hurdle gate).
        """
        device = self.G.emb.weight.device
        b = torch.full((n,), int(batch_id), dtype=torch.long, device=device)
        z = torch.randn(n, self.noise_dim, device=device)
        props = self.G(z, b)
        if return_counts:
            return props, sample_counts(props, depth=depth or self.count_depth)
        return props

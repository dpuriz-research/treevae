"""
treevae/mbgan.py — MB-GAN baseline (batch-conditional WGAN-GP).

A non-tree, non-VAE generative baseline for the tree-vs-non-tree comparison,
adapted from MB-GAN (Rong et al., 2021, "MB-GAN: Microbiome Simulation via
Generative Adversarial Network"), which trains a Wasserstein GAN to emulate
microbiome relative-abundance vectors.

This implementation is **covariate-conditional** on the study/sequencing batch —
the single modelled covariate s_n of this project (see model.py) — so it slots
into the same per-batch generation + evaluation as `TreeRatioVAE` / `FlatVAE`:

  Generator  G(z, s): noise z ~ N(0, I) + batch embedding → logits → softmax = p
  Critic     D(x, s): CLR(p) + batch embedding → scalar score
  Objective  WGAN with gradient penalty (Gulrajani et al., 2017), λ_gp = 10

Faithfulness notes vs. the published MB-GAN: the paper trains an unconditional
WGAN-GP on relative-abundance vectors with dense generator/critic stacks; the two
deliberate deviations here are (a) the conditioning embedding, without which the
model could not be compared per batch against the conditional models, and (b) the
critic reading centred-log-ratio coordinates rather than raw proportions, which
is the standard compositional geometry and keeps the gradient penalty (taken on
CLR interpolates) well-scaled on the simplex.  Everything else — the Wasserstein
objective, λ_gp = 10, n_critic = 5 critic steps per generator step, and the
softmax output layer — follows the paper.

`generate(...)` matches the VAE interface (returns proportions, optionally
Multinomial counts), so the fidelity suite treats every model identically.
Setting `unconditional=True` drops the embeddings entirely, giving the paper's
own unconditional model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from components import MLP
from .model import REAL_DEPTH_MODES
from .tree import sample_counts, bootstrap_batch_depth


def _clr(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Centred log-ratio of a simplex batch (eps-clamped for zeros)."""
    logp = torch.log(p.clamp_min(eps))
    return logp - logp.mean(dim=-1, keepdim=True)


class _CovEmbedding(nn.Module):
    """Covariate embedding, or a zero-width no-op when unconditional."""

    def __init__(self, n_levels, emb_dim):
        super().__init__()
        self.out_dim = emb_dim if n_levels > 1 else 0
        self.emb = nn.Embedding(n_levels, emb_dim) if self.out_dim else None
        if self.emb is not None:
            nn.init.normal_(self.emb.weight, std=0.1)

    def forward(self, x, s):
        if self.emb is None or s is None:
            return x
        return torch.cat([x, self.emb(s)], dim=-1)


class _Generator(nn.Module):
    def __init__(self, K, n_levels, noise_dim, emb_dim, hidden, n_layers):
        super().__init__()
        self.noise_dim = noise_dim
        self.cond = _CovEmbedding(n_levels, emb_dim)
        self.net = MLP(noise_dim + self.cond.out_dim, K, n_hidden=hidden,
                       n_layers=n_layers)

    def forward(self, z, s):
        return F.softmax(self.net(self.cond(z, s)), dim=-1)   # simplex proportions


class _Critic(nn.Module):
    def __init__(self, K, n_levels, emb_dim, hidden, n_layers):
        super().__init__()
        self.cond = _CovEmbedding(n_levels, emb_dim)
        self.net = MLP(K + self.cond.out_dim, 1, n_hidden=hidden, n_layers=n_layers)

    def forward(self, x_clr, s):
        return self.net(self.cond(x_clr, s)).squeeze(-1)      # (B,) Wasserstein score


class MBGAN(nn.Module):
    """Covariate-conditional WGAN-GP over CLR-space microbiome compositions."""

    #: a GAN has no encoder: mode="vamp" CANNOT be honoured. Declared so the
    #: scorer refuses to compare prior samples against VAMP samples by accident.
    supports_vamp = False

    def __init__(self, K, n_batches, noise_dim=32, emb_dim=16, hidden=128,
                 n_layers=2, count_depth=100_000, gp_lambda=10.0, n_critic=5,
                 unconditional=False, batch_depth_pool=None,
                 batch_depth_pool_n=None):
        super().__init__()
        if isinstance(count_depth, str) and count_depth not in REAL_DEPTH_MODES:
            raise ValueError(
                f"count_depth must be an int or one of the real-depth sentinels "
                f"{REAL_DEPTH_MODES}, got {count_depth!r}")
        if isinstance(count_depth, str) and batch_depth_pool_n is None:
            raise ValueError(
                f"count_depth={count_depth!r} needs a real batch_depth_pool/"
                "batch_depth_pool_n from the bundle — got neither.")
        self.K, self.n_batches = K, n_batches
        self.unconditional = bool(unconditional)
        self.n_levels = 1 if self.unconditional else int(n_batches)
        self.noise_dim   = noise_dim
        self.count_depth = count_depth
        self.gp_lambda   = gp_lambda
        self.n_critic    = n_critic
        self.G = _Generator(K, self.n_levels, noise_dim, emb_dim, hidden, n_layers)
        self.D = _Critic(K, self.n_levels, emb_dim, hidden, n_layers)
        # No encoder/reconstruct() path (a GAN has no q(u|x)), so this is only
        # ever consulted for GENERATION — see generate() below.
        self.register_buffer(
            "batch_depth_pool",
            (batch_depth_pool if batch_depth_pool is not None
             else torch.zeros(n_batches, 1)).float(), persistent=False)
        self.register_buffer(
            "batch_depth_pool_n",
            (batch_depth_pool_n if batch_depth_pool_n is not None
             else torch.ones(n_batches, dtype=torch.long)).long(), persistent=False)

    def _cov(self, s):
        """None under unconditional, so the embeddings are bypassed entirely."""
        return None if self.n_levels <= 1 else s

    # ── WGAN-GP losses ─────────────────────────────────────────────────────────
    def _gradient_penalty(self, real_clr, fake_clr, s):
        eps = torch.rand(real_clr.shape[0], 1, device=real_clr.device)
        inter = (eps * real_clr + (1 - eps) * fake_clr).requires_grad_(True)
        score = self.D(inter, s)
        grad = torch.autograd.grad(
            outputs=score, inputs=inter,
            grad_outputs=torch.ones_like(score),
            create_graph=True, retain_graph=True)[0]
        return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()

    def critic_loss(self, real_props, s=None):
        s = self._cov(s)
        real_clr = _clr(real_props)
        z = torch.randn(real_props.shape[0], self.noise_dim, device=real_props.device)
        fake_clr = _clr(self.G(z, s)).detach()
        d_real = self.D(real_clr, s).mean()
        d_fake = self.D(fake_clr, s).mean()
        gp = self._gradient_penalty(real_clr, fake_clr, s)
        loss = d_fake - d_real + self.gp_lambda * gp
        return loss, {"d_real": d_real.detach(), "d_fake": d_fake.detach(),
                      "gp": gp.detach(), "w_est": (d_real - d_fake).detach()}

    def generator_loss(self, s, n=None):
        n = n if n is not None else s.shape[0]
        device = next(self.G.parameters()).device
        s = self._cov(s)
        z = torch.randn(n, self.noise_dim, device=device)
        fake_clr = _clr(self.G(z, s))
        return -self.D(fake_clr, s).mean()

    # ── generation (matches the VAE family's interface) ────────────────────────
    @torch.no_grad()
    def generate(self, batch_id, n, mode="prior", vamp_counts=None, vamp_s=None,
                 return_counts=False, depth=None, apply_gate=True, cov_free=False,
                 **_ignored):
        """Generate ``n`` samples conditioned on covariate level ``batch_id``.

        ``mode``/``vamp_*``/``apply_gate`` are accepted for interface parity with
        the VAEs but unused (a GAN has no encoder/VAMP or zero-inflation gate).
        ``cov_free=True`` generates at reference level 0 — a GAN has no encoder,
        so there is no per-sample batch-free representation to recover; this is
        the honest best-effort and callers should label it as such.
        """
        device = next(self.G.parameters()).device
        s = torch.full((n,), 0 if cov_free else int(batch_id),
                       dtype=torch.long, device=device)
        z = torch.randn(n, self.noise_dim, device=device)
        props = self.G(z, self._cov(s))
        if return_counts:
            if depth is not None:
                d = depth
            elif (isinstance(self.count_depth, str)
                  and self.count_depth in REAL_DEPTH_MODES):
                # depth-pool key matches the covariate `s` above: reference
                # level 0 under cov_free, else the real target batch.
                d = bootstrap_batch_depth(self.batch_depth_pool,
                                          self.batch_depth_pool_n,
                                          0 if cov_free else batch_id, n)
            else:
                d = self.count_depth
            return props, sample_counts(props, depth=d)
        return props

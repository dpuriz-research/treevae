"""
treevae/model.py — TreeRatioVAE.

A VAE in tree-ratio (log-odds) space with a per-taxon Bernoulli hurdle gate, and
two ways to condition on study/sequencing batch:

  batch_mode="fixed"          (default)
    FiLM conditioning on a learned per-batch embedding (point estimate); the
    encoder also reads the batch.  Latent z is sample-specific.

  batch_mode="random_effect"
    Batch is a LEARNED RANDOM EFFECT: a per-batch latent r_b with a variational
    posterior q(r_b)=N(μ_b, σ_b²) and a Normal prior N(0, τ²) (τ = learnable
    random-effect SD).  r_b drives FiLM γ/β in the decoder + gate.  The encoder
    is BATCH-FREE, so the latent (called u here) is debatched — batch variation
    is explained away by r_b.  Setting r_b=0 yields batch-corrected outputs.

Encoder conditioning is chosen INDEPENDENTLY of batch_mode by ``enc_cond``:

  enc_cond="batch"  (default, legacy)
    The encoder reads b_n (FiLM in fixed mode; batch-free MLP in random_effect).
    Reproduces every pre-existing checkpoint.

  enc_cond="label"  (MrVI-faithful)
    The encoder FiLM-conditions on the TARGET covariate s_n and NEVER on the
    nuisance batch b_n — so u is batch-free by construction and batch enters
    only the decoder + gate.  This mirrors MrVI's _EncoderXU, whose q(u|x,s)
    conditions on the sample (ConditionalNormalization) but not on batch; batch
    is a decoder-only nuisance.  Combine with either batch_mode (fixed FiLM or
    pooled r_b) for the decoder-side batch representation.

Common to both:
  feature  ψ̂ = empirical_psi(counts)                          (B, n_nodes)
  decoder  p(ψ | u, batch)                                    (B, n_nodes)
  gate     π(batch) = σ(bias_k + batch_k)                     (B, K)  ABUNDANCE-INDEPENDENT
  likelihood  log p(x|·) = Σ_A Binomial split (abundance)
                         + Σ_k Bernoulli(1[x_k>0]|π_k) (presence)

The presence gate is decoupled from the abundance latent u: prevalence depends
only on a per-taxon bias + batch (presence ⊥ abundance | batch), a proper hurdle.
  ELBO = E_q[log p(x|·)] − β·KL(q(u)‖N(0,I))  [− β·KL(q(r)‖N(0,τ²))/N  if RE]

Optional ``psi_explicit_effects=True`` (off by default) adds the LTN paper's
(arXiv 2106.15051) explicit node-space structure directly in ψ, ALONGSIDE the
FiLM path above rather than replacing it:
  ψ = ψ_FiLM(z, batch)  +  psi_batch_effect[b]  +  psi_label_effect[s]  +  eps
where psi_batch_effect / psi_label_effect are additive per-node linear
embeddings (the paper's γ_g / α·s_i fixed/random-effect terms) and eps is a
second stochastic latent sampled from q(eps|x) with a GLOBAL low-rank+diagonal
correlated prior N(0, LLᵀ+diag(d)) (the paper's εᵢ(A)~N(0,σ²_ε(A)) residual,
generalised to allow cross-node correlation). See _PsiResidual.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from components import MLP, ConditionalNormalization, make_uz
from .tree import (
    ltn_log_likelihood,
    empirical_psi,
    tree_ratio_to_proportions,
    sample_counts,
)


class _FiLMStack(nn.Module):
    """Linear → FiLM(batch index, learned embedding) → GELU → MLP residual."""

    def __init__(self, d_in, d_hidden, n_batches, n_layers=1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hidden)
        self.film = ConditionalNormalization(d_hidden, n_batches)
        self.act  = nn.GELU()
        self.mlp  = MLP(d_hidden, d_hidden, n_hidden=d_hidden, n_layers=n_layers)

    def forward(self, x, b):
        h = self.act(self.film(self.proj(x), b))
        return h + self.mlp(h)


class _FiLMVecStack(nn.Module):
    """Linear → FiLM(continuous conditioning vector) → GELU → MLP residual.

    γ = 1 + Wγ·c, β = Wβ·c.  Wγ/Wβ are zero-initialised so the stack starts as a
    plain (batch-free) transform and the batch random effect emerges in training.
    """

    def __init__(self, d_in, d_hidden, d_cond, n_layers=1):
        super().__init__()
        self.proj  = nn.Linear(d_in, d_hidden)
        self.norm  = nn.LayerNorm(d_hidden, elementwise_affine=False)
        self.gamma = nn.Linear(d_cond, d_hidden)
        self.beta  = nn.Linear(d_cond, d_hidden)
        nn.init.zeros_(self.gamma.weight); nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight);  nn.init.zeros_(self.beta.bias)
        self.act = nn.GELU()
        self.mlp = MLP(d_hidden, d_hidden, n_hidden=d_hidden, n_layers=n_layers)

    def forward(self, x, c):
        h = self.proj(x)
        h = self.act((1.0 + self.gamma(c)) * self.norm(h) + self.beta(c))
        return h + self.mlp(h)


class _MLPStack(nn.Module):
    """Batch-free Linear → LayerNorm → GELU → MLP residual (debatched encoder)."""

    def __init__(self, d_in, d_hidden, n_layers=1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hidden)
        self.norm = nn.LayerNorm(d_hidden)
        self.act  = nn.GELU()
        self.mlp  = MLP(d_hidden, d_hidden, n_hidden=d_hidden, n_layers=n_layers)

    def forward(self, x):
        h = self.act(self.norm(self.proj(x)))
        return h + self.mlp(h)


class _LabelFiLMStack(nn.Module):
    """Linear → FiLM(label index s_n) → GELU → MLP residual.  BATCH-FREE encoder.

    The MrVI-faithful encoder conditioning (``enc_cond="label"``): the posterior
    q(u | x, s_n) reads the TARGET covariate s_n so u can be disentangled from it
    — mirroring MrVI's _EncoderXU, which FiLMs (ConditionalNormalization) on the
    sample — while NEVER seeing the nuisance batch b_n.  Batch is therefore kept
    out of the latent by construction; it enters only the decoder + gate.  When
    n_labels==1 this degrades to a plain (label-agnostic) batch-free transform.
    """

    def __init__(self, d_in, d_hidden, n_labels, n_layers=1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hidden)
        self.film = ConditionalNormalization(d_hidden, max(n_labels, 1))
        self.act  = nn.GELU()
        self.mlp  = MLP(d_hidden, d_hidden, n_hidden=d_hidden, n_layers=n_layers)

    def forward(self, x, s):
        h = self.act(self.film(self.proj(x), s))
        return h + self.mlp(h)


class _BatchRandomEffect(nn.Module):
    """Per-batch latent r_b with q(r_b)=N(μ_b, σ_b²) and prior N(0, τ²), τ learned."""

    def __init__(self, n_batches, d):
        super().__init__()
        self.mean   = nn.Embedding(n_batches, d)
        self.logvar = nn.Embedding(n_batches, d)
        nn.init.zeros_(self.mean.weight)
        nn.init.constant_(self.logvar.weight, -4.0)        # start near-deterministic
        self.prior_logsigma = nn.Parameter(torch.zeros(d))  # log τ (random-effect SD)

    def sample(self, b):
        m, lv = self.mean(b), self.logvar(b)
        return m + torch.exp(0.5 * lv) * torch.randn_like(m)

    def mean_of(self, b):
        return self.mean(b)

    def kl_total(self):
        """Σ_b KL(N(μ_b,σ_b²) ‖ N(0, τ²)) over all batches and dims (scalar)."""
        m, lv = self.mean.weight, self.logvar.weight
        ps    = self.prior_logsigma                         # (d,)
        tau2  = torch.exp(2.0 * ps)
        kl = ps - 0.5 * lv + (lv.exp() + m ** 2) / (2.0 * tau2) - 0.5
        return kl.sum()


class _PrevalenceGate(nn.Module):
    """Abundance-INDEPENDENT per-taxon presence gate π(batch) = σ(bias + batch term).

    Decoupled from the abundance latent z: presence is driven only by a learned
    per-taxon bias (the global prevalence logit) plus a batch contribution —
    fixed mode: a per-(batch, taxon) embedding; random_effect: a linear map from
    r_b.  So within a batch every sample shares the same presence probabilities,
    independent of its composition (a proper hurdle: presence ⊥ abundance | batch).
    """

    def __init__(self, K, n_batches, batch_mode, re_dim):
        super().__init__()
        self.batch_mode = batch_mode
        self.bias = nn.Parameter(torch.zeros(K))          # global per-taxon prevalence logit
        if batch_mode == "fixed":
            self.batch = nn.Embedding(n_batches, K)
            nn.init.zeros_(self.batch.weight)
        else:
            self.batch = nn.Linear(re_dim, K)
            nn.init.zeros_(self.batch.weight); nn.init.zeros_(self.batch.bias)

    def forward(self, cond):
        """cond = batch index (fixed) or r_b vector (random_effect)."""
        return self.bias + self.batch(cond)


class _PsiResidual(nn.Module):
    """Explicit residual noise eps directly in (K-1)-dim psi-space (LTN paper,
    arXiv 2106.15051: psi_i(A) = ... + eps_i(A), eps_i(A) ~ N(0, sigma_eps^2(A))).

    Implemented as a second stochastic layer on top of the existing low-dim VAE
    latent z: an amortized mean-field posterior q(eps|x) = N(mu(h), diag(sigma^2(h)))
    read off the encoder hidden state h, with a GLOBAL (shared across samples)
    low-rank-plus-diagonal prior p(eps) = N(0, Sigma), Sigma = L L^T + diag(d).
    The rank-r factor L lets eps carry cross-node correlation ("potentially-
    correlated noise" in the paper), which a purely diagonal sigma_eps^2(A) cannot.
    """

    def __init__(self, n_nodes: int, hidden: int, rank: int = 8):
        super().__init__()
        self.n_nodes = n_nodes
        self.rank    = rank
        self.mu_head     = nn.Linear(hidden, n_nodes)
        self.logvar_head = nn.Linear(hidden, n_nodes)
        nn.init.zeros_(self.mu_head.weight); nn.init.zeros_(self.mu_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, -4.0)   # start near-deterministic
        # Every term in kl() is degree >=2 in L (it only enters through L L^T), so
        # the gradient w.r.t. L vanishes identically at L=0 -- a zero-init would be
        # a permanent fixed point under gradient descent and could never learn any
        # cross-node correlation. Small random init breaks that degenerate saddle.
        self.L     = nn.Parameter(torch.randn(n_nodes, rank) * 0.01)
        self.log_d = nn.Parameter(torch.zeros(n_nodes))  # diag(Sigma) floor = exp(log_d)

    def posterior(self, h):
        return self.mu_head(h), self.logvar_head(h)

    @staticmethod
    def sample(mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def sample_prior(self, n: int, device):
        """Draw eps ~ N(0, L L^T + diag(d)) via eps = L @ w_r + sqrt(d) * w_K."""
        w_r = torch.randn(n, self.rank, device=device)
        w_k = torch.randn(n, self.n_nodes, device=device)
        return w_r @ self.L.t() + w_k * self.log_d.exp().sqrt()

    def kl(self, mu, logvar):
        """KL( N(mu, diag(var)) || N(0, L L^T + diag(d)) ), mean over the batch.

        Closed form via the Woodbury identity / matrix determinant lemma for the
        low-rank-plus-diagonal prior covariance Sigma = D + L L^T (D = diag(d)):
          Sigma^-1  = D^-1 - D^-1 L (I_r + L^T D^-1 L)^-1 L^T D^-1
          det(Sigma) = det(D) * det(I_r + L^T D^-1 L)
        """
        var = logvar.exp()                                  # (B, n_nodes)
        d   = self.log_d.exp()                               # (n_nodes,)
        L   = self.L                                         # (n_nodes, r)
        r   = L.shape[1]

        d_inv = 1.0 / d
        A  = L * d_inv.unsqueeze(-1)                          # D^-1 L        (n_nodes, r)
        M  = torch.eye(r, device=L.device, dtype=L.dtype) + L.t() @ A  # (r, r)
        M_inv = torch.linalg.inv(M)

        AM = A @ M_inv                                        # (n_nodes, r)
        diag_sigma_inv = d_inv - (A * AM).sum(-1)             # diag(Sigma^-1)  (n_nodes,)

        trace_term = (diag_sigma_inv.unsqueeze(0) * var).sum(-1)       # (B,)

        At_mu = mu @ A                                         # (B, r)
        quad  = ((mu ** 2) * d_inv.unsqueeze(0)).sum(-1) - (At_mu @ M_inv * At_mu).sum(-1)

        logdet_sigma_p = d.log().sum() + torch.logdet(M)
        logdet_sigma_q = logvar.sum(-1)                        # (B,)

        kl = 0.5 * (trace_term + quad - self.n_nodes + logdet_sigma_p - logdet_sigma_q)
        return kl.mean()


def uz_z_and_penalty(uz, pz_scale, u, s):
    """MrVI-faithful u→z decomposition + z/u penalty.

    Mirrors YosefLab/mrvi ``_module.py``: z = z_base + eps (eps = the uz module's
    sample-specific residual, == z - z_base), with prior peps = N(0, exp(pz_scale))
    on eps and penalty ``kl_z = -peps.log_prob(eps).sum(-1)`` (summed over latent
    dims, averaged over cells), added to the ELBO under the same kl_weight as
    kl_u.

    ``pz_scale`` is FIXED by default (mirrors mrvi's ``learn_z_u_prior_scale=False``
    default — see TreeRatioVAE.__init__): a constant-width N(0, exp(pz_scale)) prior
    regularises eps toward a fixed scale without forcing it to zero. If pz_scale
    were instead learned jointly with eps (mrvi's opt-in ``learn_z_u_prior_scale``),
    the optimiser can shrink the prior scale and eps to 0 together — as scale,eps→0
    in lockstep, -log_prob(eps;0,scale)→ -inf, an unbounded free reduction in loss.
    That degenerate joint collapse is invisible to an eps/prior RATIO check (it
    stays ~1 throughout) and only shows up as both curves drifting to 0 over many
    epochs. Fixed pz_scale removes this failure mode entirely.

    Returns (z, kl_z, eps_sqnorm).  When uz is inactive (None / s is None):
    z = u, kl_z = 0, eps_sqnorm = 0.
    """
    if uz is None or s is None:
        zero = u.new_zeros(())
        return u, zero, zero
    z_base, eps = uz(u, s)
    z = z_base + eps
    peps = torch.distributions.Normal(torch.zeros_like(pz_scale), torch.exp(pz_scale))
    kl_z = -peps.log_prob(eps).sum(-1).mean()
    return z, kl_z, eps.pow(2).sum(-1).mean()


class TreeRatioVAE(nn.Module):
    def __init__(
        self,
        n_nodes:     int,
        K:           int,
        n_batches:   int,
        left_mask:   torch.Tensor,
        parent_mask: torch.Tensor,
        latent_dim:  int = 16,
        hidden:      int = 128,
        n_layers:    int = 2,
        count_depth: int = 100_000,
        batch_mode:  str = "fixed",     # "fixed" | "random_effect"
        re_dim:      int = 16,          # random-effect dimension (random_effect mode)
        n_labels:    int = 1,           # disease/target covariate labels (1 = unconditional)
        uz_type:     str = "film",      # s_n (u→z) conditioner: film|linear|mlp|attention|xattn1|mhattn
        enc_cond:    str = "batch",     # encoder conditioning: "batch" (legacy) | "label" (MrVI-faithful: FiLM on s_n, never b_n)
        zu_prior_scale:       float = 0.0,   # log-scale of the FIXED eps prior (mrvi default)
        learn_zu_prior_scale: bool  = False, # opt-in empirical-Bayes; see uz_z_and_penalty
        kl_z_weight: float = 1.0,       # extra multiplier on kl_z, on top of beta (see elbo)
        psi_explicit_effects: bool = False,  # LTN-paper-faithful psi-space noise + linear
                                              # batch/label effects (see _PsiResidual); off
                                              # by default, FiLM is the production path
        psi_noise_rank: int = 8,        # rank r of the eps prior's low-rank factor L
    ):
        super().__init__()
        assert batch_mode in ("fixed", "random_effect")
        assert enc_cond in ("batch", "label")
        self.n_nodes     = n_nodes
        self.K           = K
        self.n_batches   = n_batches
        self.latent_dim  = latent_dim
        self.count_depth = count_depth
        self.batch_mode  = batch_mode
        self.enc_cond    = enc_cond
        self.n_labels    = n_labels
        self.kl_z_weight = kl_z_weight

        self.register_buffer("left_mask",   left_mask.float())
        self.register_buffer("parent_mask", parent_mask.float())

        # decoder (+ random-effect): selected by batch_mode (UNCHANGED).
        if batch_mode == "fixed":
            self.dec  = _FiLMStack(latent_dim, hidden, n_batches, n_layers)
        else:  # random_effect: RE-FiLM decoder driven by r_b
            self.re   = _BatchRandomEffect(n_batches, re_dim)
            self.dec  = _FiLMVecStack(latent_dim, hidden, re_dim, n_layers)
        # encoder: enc_cond selects the encoder's conditioning covariate.
        #   "label"  (MrVI-faithful) — FiLM on s_n (target), NEVER b_n, so u is
        #            batch-free by construction (batch enters only dec/gate),
        #            mirroring MrVI's _EncoderXU (sample-conditioned, batch-free).
        #   "batch"  (legacy default) — fixed→FiLM on b_n; random_effect→batch-free
        #            MLP. Reproduces every pre-existing checkpoint exactly.
        if enc_cond == "label":
            self.enc  = _LabelFiLMStack(n_nodes, hidden, n_labels, n_layers)
        elif batch_mode == "fixed":
            self.enc  = _FiLMStack(n_nodes, hidden, n_batches, n_layers)
        else:
            self.enc  = _MLPStack(n_nodes, hidden, n_layers)

        # u→z: disease/target covariate effect (MrVI-style; identity when n_labels<=1)
        self.uz_type = uz_type
        self.uz = make_uz(uz_type, L=latent_dim, n_samples=n_labels,
                          L_u=latent_dim) if n_labels > 1 else None
        # prior log-scale on eps=z-z_base (mrvi pz_scale). FIXED by default
        # (mrvi's learn_z_u_prior_scale=False) — see uz_z_and_penalty for why a
        # LEARNED scale lets eps and the prior collapse to 0 together.
        self.learn_zu_prior_scale = learn_zu_prior_scale
        if self.uz is not None:
            init = torch.full((latent_dim,), float(zu_prior_scale))
            if learn_zu_prior_scale:
                self.pz_scale = nn.Parameter(init)
            else:
                self.register_buffer("pz_scale", init)
        else:
            self.pz_scale = None

        # abundance-independent presence gate (does NOT read z)
        self.gate = _PrevalenceGate(K, n_batches, batch_mode, re_dim)

        self.enc_mu     = nn.Linear(hidden, latent_dim)
        self.enc_logvar = nn.Linear(hidden, latent_dim)
        self.dec_psi    = nn.Linear(hidden, n_nodes)

        # explicit psi-space structure (LTN paper, arXiv 2106.15051): a second
        # stochastic residual eps with a correlated low-rank+diagonal prior, plus
        # additive per-node linear batch/label effects, alongside (not replacing)
        # the FiLM conditioning above. See _PsiResidual / decode() / elbo().
        self.psi_explicit_effects = psi_explicit_effects
        if psi_explicit_effects:
            self.psi_residual = _PsiResidual(n_nodes, hidden, rank=psi_noise_rank)
            self.psi_batch_effect = nn.Embedding(n_batches, n_nodes)
            nn.init.zeros_(self.psi_batch_effect.weight)
            self.psi_label_effect = (nn.Embedding(n_labels, n_nodes)
                                      if n_labels > 1 else None)
            if self.psi_label_effect is not None:
                nn.init.zeros_(self.psi_label_effect.weight)
        else:
            self.psi_residual     = None
            self.psi_batch_effect = None
            self.psi_label_effect = None

    def _apply_uz(self, u, s):
        """u→z disease conditioning (no-op when s is None or uz not instantiated)."""
        if self.uz is None or s is None:
            return u
        z_base, eps = self.uz(u, s)
        return z_base + eps

    # ── inference (u is the latent; "debatched" in random_effect mode) ─────────
    def _enc_hidden(self, counts, b, s=None):
        psi_hat = empirical_psi(counts, self.left_mask, self.parent_mask)
        if self.enc_cond == "label":
            if s is None:                                  # reference label fallback
                s = torch.zeros(counts.shape[0], dtype=torch.long, device=counts.device)
            return self.enc(psi_hat, s)
        if self.batch_mode == "random_effect":
            return self.enc(psi_hat)
        return self.enc(psi_hat, b)

    def encode(self, counts, b, s=None):
        h = self._enc_hidden(counts, b, s)
        return self.enc_mu(h), self.enc_logvar(h)

    @staticmethod
    def reparam(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def _batch_cond(self, b, re_mode="sample"):
        """Conditioning passed to the decoder/gate stacks."""
        if self.batch_mode == "fixed":
            return b                                        # index for FiLM embedding
        if re_mode == "sample":
            return self.re.sample(b)
        if re_mode == "mean":
            return self.re.mean_of(b)
        if re_mode == "zero":                               # debatched
            return torch.zeros(b.shape[0], self.re.mean.embedding_dim, device=b.device)
        raise ValueError(f"unknown re_mode {re_mode!r}")

    def decode(self, z, b, re_mode="sample", eps=None, s=None):
        """Returns (psi, gate_logits). Gate is abundance-independent (ignores z).

        eps: optional (B, n_nodes) explicit psi-space residual (LTN paper's
            eps_i(A) term; see _PsiResidual), added directly to psi.
        s:   optional label index for the additive per-node label effect
            (paper's alpha*s_i term); no-op when psi_label_effect is unset.
        """
        c = self._batch_cond(b, re_mode)
        psi = self.dec_psi(self.dec(z, c))
        if self.psi_batch_effect is not None:
            psi = psi + self.psi_batch_effect(b)
        if self.psi_label_effect is not None and s is not None:
            psi = psi + self.psi_label_effect(s)
        if eps is not None:
            psi = psi + eps
        return psi, self.gate(c)

    # ── ELBO ───────────────────────────────────────────────────────────────────
    def elbo(self, counts, b, s=None, beta: float = 1.0, n_train: int = None):
        h = self._enc_hidden(counts, b, s)
        mu, logvar = self.enc_mu(h), self.enc_logvar(h)
        u = self.reparam(mu, logvar)
        # MrVI u→z: z=z_base+eps, with eps-prior penalty kl_z (added to the ELBO)
        z, kl_z, zu_penalty = uz_z_and_penalty(self.uz, self.pz_scale, u, s)

        # explicit psi-space residual (LTN-paper-faithful; off unless
        # psi_explicit_effects=True): a second stochastic layer in node-space
        # with a correlated low-rank+diagonal prior, distinct from kl_z/kl_u.
        if self.psi_residual is not None:
            eps_mu, eps_logvar = self.psi_residual.posterior(h)
            eps    = self.psi_residual.sample(eps_mu, eps_logvar)
            kl_eps = self.psi_residual.kl(eps_mu, eps_logvar)
        else:
            eps, kl_eps = None, counts.new_zeros(())

        psi, gate_logits = self.decode(z, b, re_mode="sample", eps=eps, s=s)

        log_lik     = ltn_log_likelihood(counts, psi, self.left_mask, self.parent_mask)
        recon_abund = -log_lik.mean()
        presence    = (counts > 0).float()
        bce         = F.binary_cross_entropy_with_logits(
            gate_logits, presence, reduction="none").sum(dim=-1)
        recon_pres  = bce.mean()
        recon       = recon_abund + recon_pres

        kl_u = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()

        # random-effect KL is a global term (one r_b per batch) → amortise over N
        if self.batch_mode == "random_effect":
            denom = float(n_train) if n_train else float(counts.shape[0])
            kl_re = self.re.kl_total() / denom
        else:
            kl_re = torch.zeros((), device=counts.device)

        # MrVI: kl_weight·(kl_u + kl_z) — eps prior shares the β/kl_warmup schedule,
        # plus an extra kl_z_weight multiplier (>1 strengthens the z/u penalty
        # relative to kl_u/kl_re, pulling eps toward equilibrium faster). kl_eps
        # (the psi-space residual) shares the same β/kl_warmup schedule too.
        loss = (recon + beta * (kl_u + kl_re) + beta * self.kl_z_weight * kl_z
                + beta * kl_eps)
        return loss, {
            "loss":        loss.detach(),
            "recon":       recon.detach(),
            "recon_abund": recon_abund.detach(),
            "recon_pres":  recon_pres.detach(),
            "kl":          kl_u.detach(),
            "kl_re":       kl_re.detach(),
            "kl_z":        (kl_z.detach() if torch.is_tensor(kl_z) else kl_z),
            "kl_eps":      (kl_eps.detach() if torch.is_tensor(kl_eps) else kl_eps),
            "zu_penalty":  (zu_penalty.detach() if torch.is_tensor(zu_penalty) else zu_penalty),
            "zu_prior":    (torch.exp(2 * self.pz_scale).sum().detach()
                            if self.pz_scale is not None else counts.new_zeros(())),
        }

    def forward(self, counts, b, s=None, beta: float = 1.0, n_train: int = None):
        return self.elbo(counts, b, s, beta, n_train)

    # ── presence-gated composition from a latent + batch conditioning ──────────
    def _gated_props(self, z, b, re_mode, apply_gate, eps=None, s=None):
        psi, gate_logits = self.decode(z, b, re_mode=re_mode, eps=eps, s=s)
        props = tree_ratio_to_proportions(psi, self.left_mask, self.parent_mask)
        if apply_gate:
            mask   = torch.bernoulli(torch.sigmoid(gate_logits))
            masked = props * mask
            empty  = masked.sum(-1, keepdim=True) == 0           # rare all-zero row
            masked = torch.where(empty, props, masked)
            props  = masked / masked.sum(-1, keepdim=True)
        return props

    # ── generation ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def generate(self, batch_id, n, mode="prior", vamp_counts=None, vamp_b=None,
                 vamp_s=None, return_counts=False, depth=None, apply_gate=True,
                 re_mode="mean", label_id=None, psi_noise=True):
        """Generate ``n`` samples conditioned on ``batch_id`` (prior or VAMP z).

        label_id: int or None. When set and the model has a disease uz module,
            applies the u→z disease conditioning for the given label index.
            Pass None for unconditional generation.
        vamp_s: optional per-sample label tensor aligned with vamp_counts. When
            the encoder is label-conditioned (enc_cond="label"), the VAMP seed is
            encoded with each reference sample's true s_n; None falls back to the
            reference label (0).  Ignored for enc_cond="batch".
        In random_effect mode the batch enters via r_b; ``re_mode`` selects its
        value ("mean" = posterior mean for that batch, "sample", or "zero" =
        debatched).  Ignored in fixed mode.
        psi_noise: when the model has an explicit psi-space residual
            (psi_explicit_effects=True), draw eps from its prior N(0,Sigma) so
            generated samples carry the same correlated node-level noise as
            real data. Ignored when psi_explicit_effects=False.
        """
        device = self.left_mask.device
        b_tgt  = torch.full((n,), int(batch_id), dtype=torch.long, device=device)
        if mode == "vamp":
            assert vamp_counts is not None and vamp_b is not None
            idx = torch.randint(0, vamp_counts.shape[0], (n,), device=device)
            s_enc = vamp_s[idx].to(device) if vamp_s is not None else None
            mu, logvar = self.encode(vamp_counts[idx].to(device),
                                     vamp_b[idx].to(device), s_enc)
            u = self.reparam(mu, logvar)
        elif mode == "prior":
            u = torch.randn(n, self.latent_dim, device=device)
        else:
            raise ValueError(f"unknown mode {mode!r}")

        s_tgt = (torch.full((n,), int(label_id), dtype=torch.long, device=device)
                 if label_id is not None else None)
        z = self._apply_uz(u, s_tgt)
        eps = (self.psi_residual.sample_prior(n, device)
               if (self.psi_residual is not None and psi_noise) else None)
        props = self._gated_props(z, b_tgt, re_mode, apply_gate, eps=eps, s=s_tgt)
        if return_counts:
            return props, sample_counts(props, depth=depth or self.count_depth)
        return props

    # ── debatched reconstruction + latent (for debatched evaluation) ───────────
    @torch.no_grad()
    def encode_u(self, counts, b, s=None):
        """Posterior-mean latent u (debatched representation in random_effect mode)."""
        mu, _ = self.encode(counts, b, s)
        return mu

    @torch.no_grad()
    def reconstruct(self, counts, b, re_mode="zero", apply_gate=True,
                    return_counts=False, depth=None, s=None, psi_noise=True):
        """Reconstruct each sample from its posterior-mean u (and, when the model
        has an explicit psi-space residual, its posterior-mean eps).

        re_mode="zero" gives the batch-corrected (debatched) composition; "mean"
        keeps the sample's own batch effect.
        """
        h = self._enc_hidden(counts, b, s)
        u = self.enc_mu(h)
        z = self._apply_uz(u, s)
        eps = None
        if self.psi_residual is not None and psi_noise:
            eps, _ = self.psi_residual.posterior(h)
        props = self._gated_props(z, b, re_mode, apply_gate, eps=eps, s=s)
        if return_counts:
            return props, sample_counts(props, depth=depth or self.count_depth)
        return props


class FlatVAE(nn.Module):
    """Tree-FREE baseline: identical VAE machinery as TreeRatioVAE (FiLM batch
    conditioning, per-taxon hurdle gate, both batch modes, VAMP generation) but
    with NO phylogenetic tree.

    The tree-ratio binomial likelihood is replaced by a flat softmax/Multinomial
    head over the K taxa directly:
        encoder feature  = CLR(counts)                 (B, K)
        decoder          → logits → p = softmax(logits)
        likelihood       = Σ_k x_k · log p_k           (Multinomial)
                         + Σ_k Bernoulli(1[x_k>0]|π_k) (same hurdle gate)
    Everything else (latent, prior, FiLM, KL, generation) matches TreeRatioVAE,
    so a side-by-side comparison isolates the effect of the tree.
    """

    def __init__(self, K, n_batches, latent_dim=16, hidden=128, n_layers=2,
                 count_depth=100_000, batch_mode="fixed", re_dim=16, n_labels=1,
                 uz_type="film", zu_prior_scale=0.0, learn_zu_prior_scale=False,
                 kl_z_weight=1.0, enc_cond="batch"):
        super().__init__()
        assert batch_mode in ("fixed", "random_effect")
        assert enc_cond in ("batch", "label")
        self.K, self.n_batches = K, n_batches
        self.latent_dim, self.count_depth, self.batch_mode = latent_dim, count_depth, batch_mode
        self.enc_cond = enc_cond
        self.n_labels = n_labels
        self.uz_type = uz_type
        self.kl_z_weight = kl_z_weight

        # decoder (+ random-effect): selected by batch_mode (UNCHANGED)
        if batch_mode == "fixed":
            self.dec  = _FiLMStack(latent_dim, hidden, n_batches, n_layers)
        else:
            self.re   = _BatchRandomEffect(n_batches, re_dim)
            self.dec  = _FiLMVecStack(latent_dim, hidden, re_dim, n_layers)
        # encoder: enc_cond="label" → FiLM on s_n (batch-free); else legacy
        if enc_cond == "label":
            self.enc  = _LabelFiLMStack(K, hidden, n_labels, n_layers)
        elif batch_mode == "fixed":
            self.enc  = _FiLMStack(K, hidden, n_batches, n_layers)
        else:
            self.enc  = _MLPStack(K, hidden, n_layers)

        self.uz = make_uz(uz_type, L=latent_dim, n_samples=n_labels,
                          L_u=latent_dim) if n_labels > 1 else None
        self.learn_zu_prior_scale = learn_zu_prior_scale
        if self.uz is not None:
            init = torch.full((latent_dim,), float(zu_prior_scale))
            if learn_zu_prior_scale:
                self.pz_scale = nn.Parameter(init)
            else:
                self.register_buffer("pz_scale", init)
        else:
            self.pz_scale = None

        # abundance-independent presence gate (does NOT read z)
        self.gate = _PrevalenceGate(K, n_batches, batch_mode, re_dim)

        self.enc_mu     = nn.Linear(hidden, latent_dim)
        self.enc_logvar = nn.Linear(hidden, latent_dim)
        self.dec_logits = nn.Linear(hidden, K)

    @staticmethod
    def _clr(counts, eps=1e-6):
        p = counts / counts.sum(-1, keepdim=True).clamp_min(1.0)
        logp = torch.log(p.clamp_min(eps))
        return logp - logp.mean(-1, keepdim=True)

    def encode(self, counts, b, s=None):
        feat = self._clr(counts)
        if self.enc_cond == "label":
            if s is None:
                s = torch.zeros(counts.shape[0], dtype=torch.long, device=counts.device)
            h = self.enc(feat, s)
        elif self.batch_mode == "random_effect":
            h = self.enc(feat)
        else:
            h = self.enc(feat, b)
        return self.enc_mu(h), self.enc_logvar(h)

    @staticmethod
    def reparam(mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)

    def _batch_cond(self, b, re_mode="sample"):
        if self.batch_mode == "fixed":
            return b
        if re_mode == "sample": return self.re.sample(b)
        if re_mode == "mean":   return self.re.mean_of(b)
        if re_mode == "zero":   return torch.zeros(b.shape[0], self.re.mean.embedding_dim, device=b.device)
        raise ValueError(re_mode)

    def decode(self, z, b, re_mode="sample"):
        c = self._batch_cond(b, re_mode)
        return self.dec_logits(self.dec(z, c)), self.gate(c)

    def _apply_uz(self, u, s):
        if self.uz is None or s is None:
            return u
        z_base, eps = self.uz(u, s)
        return z_base + eps

    def elbo(self, counts, b, s=None, beta=1.0, n_train=None):
        mu, logvar = self.encode(counts, b, s)
        u = self.reparam(mu, logvar)
        z, kl_z, zu_penalty = uz_z_and_penalty(self.uz, self.pz_scale, u, s)
        logits, gate_logits = self.decode(z, b, re_mode="sample")

        logp        = F.log_softmax(logits, dim=-1)
        recon_abund = -(counts * logp).sum(-1).mean()                 # Multinomial NLL
        presence    = (counts > 0).float()
        recon_pres  = F.binary_cross_entropy_with_logits(
            gate_logits, presence, reduction="none").sum(-1).mean()
        recon = recon_abund + recon_pres

        kl_u = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(-1).mean()
        if self.batch_mode == "random_effect":
            denom = float(n_train) if n_train else float(counts.shape[0])
            kl_re = self.re.kl_total() / denom
        else:
            kl_re = torch.zeros((), device=counts.device)

        loss = recon + beta * (kl_u + kl_re) + beta * self.kl_z_weight * kl_z
        return loss, {"loss": loss.detach(), "recon": recon.detach(),
                      "recon_abund": recon_abund.detach(), "recon_pres": recon_pres.detach(),
                      "kl": kl_u.detach(), "kl_re": kl_re.detach(),
                      "kl_z": (kl_z.detach() if torch.is_tensor(kl_z) else kl_z),
                      "zu_penalty": (zu_penalty.detach() if torch.is_tensor(zu_penalty) else zu_penalty),
                      "zu_prior": (torch.exp(2 * self.pz_scale).sum().detach()
                                   if self.pz_scale is not None else counts.new_zeros(()))}

    def forward(self, counts, b, s=None, beta=1.0, n_train=None):
        return self.elbo(counts, b, s, beta, n_train)

    def _gated_props(self, z, b, re_mode, apply_gate):
        logits, gate_logits = self.decode(z, b, re_mode=re_mode)
        props = F.softmax(logits, dim=-1)
        if apply_gate:
            mask   = torch.bernoulli(torch.sigmoid(gate_logits))
            masked = props * mask
            empty  = masked.sum(-1, keepdim=True) == 0
            masked = torch.where(empty, props, masked)
            props  = masked / masked.sum(-1, keepdim=True)
        return props

    @torch.no_grad()
    def generate(self, batch_id, n, mode="prior", vamp_counts=None, vamp_b=None,
                 vamp_s=None, return_counts=False, depth=None, apply_gate=True,
                 re_mode="mean", label_id=None):
        device = self.enc_mu.weight.device
        b_tgt  = torch.full((n,), int(batch_id), dtype=torch.long, device=device)
        if mode == "vamp":
            assert vamp_counts is not None and vamp_b is not None
            idx = torch.randint(0, vamp_counts.shape[0], (n,), device=device)
            s_enc = vamp_s[idx].to(device) if vamp_s is not None else None
            mu, logvar = self.encode(vamp_counts[idx].to(device),
                                     vamp_b[idx].to(device), s_enc)
            u = self.reparam(mu, logvar)
        else:
            u = torch.randn(n, self.latent_dim, device=device)
        s_tgt = (torch.full((n,), int(label_id), dtype=torch.long, device=device)
                 if label_id is not None else None)
        z = self._apply_uz(u, s_tgt)
        props = self._gated_props(z, b_tgt, re_mode, apply_gate)
        if return_counts:
            return props, sample_counts(props, depth=depth or self.count_depth)
        return props

    @torch.no_grad()
    def encode_u(self, counts, b, s=None):
        return self.encode(counts, b, s)[0]

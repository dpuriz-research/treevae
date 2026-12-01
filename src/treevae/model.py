"""
treevae/model.py — TreeRatioVAE / FlatVAE under the SINGLE-COVARIATE design.

THE COVARIATE IS THE BATCH.  There is exactly one modelled covariate, ``s_n``,
and it is the study / sequencing batch (config ``batch_col``, default
``study_name``).  Phenotype columns (disease, age_category, …) are NOT modelled
any more — they are carried through to ``bundle["metadata"]`` for the dashboard
to colour, filter and score by, but the generative model never sees them.

    s_n = study/batch index      (or nothing at all, ``unconditional_sn=true``)

MrVI-style, with batch playing the role MrVI gives the sample:

    u  ~ q(u | x, s)             encoder FiLM-conditioned on s   → BATCH-CORRECTED
    z  = u + g(u, s)             u→z residual, CROSS-ATTENTION   → batch-specific
    x  ~ p(x | z)                decoder is COVARIATE-FREE
    pi = pi(s)                   zero-inflation gate, abundance-independent

Optional matched stochastic latent batch effect (off by default):

    r  ~ q(r | x,u,s)            during ELBO/reconstruction
    r  ~ p(r | u,s)              during prior/VAMP generation
    z  = u + g(u,s) + r

Its analytic KL(q||p) shares beta's warm-up schedule.  This differs from the
historical deterministic u->z residual penalty: a posterior-only r may improve
fits but cannot generate, whereas the paired p(r|u,s) can.

``u`` is the batch-free representation *by construction* (the decoder cannot see
s, so everything batch-specific has to travel through the u→z residual), which is
why decoding ``u`` directly — ``reconstruct(..., cov_free=True)`` — is an EXACT
batch-corrected reconstruction rather than the approximate post-hoc subtraction
the retired ``batch_mode="random_effect"`` / ``re_mode="zero"`` path performed.
That older two-step correction, its adversarial (GRL) sibling, and the z/v batch
diagnostics now live in ``archive/batch_second_step/``.

TWO LOSS MODES (config ``loss_mode``)
    "elbo"       loss = recon + beta * (kl_u + kl_subj)
    "elbo_mrvi"  loss = recon + beta * (kl_u + kl_subj)
                        + beta * kl_z_weight * kl_z
                 with kl_z = -log N(eps; 0, exp(pz_scale)), eps = g(u,s):
                 MrVI's penalty on how far the deterministic covariate map moves
                 the latent (separate from an optional stochastic r)
                 (YosefLab/mrvi ``_module.py``).  See ``uz_z_and_penalty``.

Optional ``psi_explicit_effects=True`` (TreeRatioVAE only, off by default) adds
the LTN paper's explicit node-space structure directly in psi, ALONGSIDE the
neural path: psi = psi_dec(z) + psi_cov_effect[s] + eps, with eps carrying a
global low-rank+diagonal prior N(0, LL^T + diag(d)) (see ``_PsiResidual``).
Set ``psi_hetero=True`` as well to decode the covariance from z, giving the
actual stochastic decoder ``psi | z ~ N(mu_psi(z), Sigma_psi(z))``.  Both are
off by default. ``u_prior`` separately offers an opt-in learned diagonal
Gaussian or MoG prior for u; the legacy N(0,I) remains the default.
"""

import math

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .depth import PoissonTotal
from .tail_temp import is_off as tail_temp_off, tail_props, tail_log_props
from components import (MLP, ConditionalNormalization, make_uz,
                        masked_composition_log_prob,
                        zero_inflated_presence_log_prob)
from .tree import (
    ltn_log_likelihood,
    betabinom_tree_loglik,
    empirical_psi,
    tree_ratio_to_proportions,
    sample_counts,
    bootstrap_batch_depth,
)

#: The two objectives.  See the module docstring and ``assemble_loss``.
LOSS_MODES = ("elbo", "elbo_mrvi")

#: ``count_depth`` sentinels meaning "N_n is the row's OWN real sequencing
#: depth", as opposed to an int meaning "resample every row to this fixed
#: depth".  The two names exist because the two loaders derive the real depth
#: differently -- cMD reads ``sample_metadata``'s ``number_reads``
#: (``data.build_dataset``, "n_reads"), HMC sums the row's own observed read
#: counts (``hmc.build_hmc_dataset``, "observed") -- but downstream they mean
#: exactly the same thing to the model: reconstruct at the input row's own
#: depth, and bootstrap a depth from the target batch's real pool when
#: generating.  "observed" used to reach here and be REJECTED, so every HMC
#: config that set it (the hmc_qc cohort included) died in the constructor.
REAL_DEPTH_MODES = ("n_reads", "observed")

#: How a GENERATED sample's sequencing depth N is drawn (config key
#: ``depth_gen``).  Orthogonal to ``count_depth``, which fixes what N_n is in
#: the DATA; this fixes the generative model of N.
#:   "empirical" (default)  bootstrap N from the target batch's real depths --
#:                          the data-derived default, unchanged behaviour.
#:   "poisson"              N ~ Poisson(lambda_b), lambda_b an ESTIMATED
#:                          per-batch rate (see ``depth_loss``).
#:   "poisson_global"       N ~ Poisson(lambda), ONE estimated rate shared by
#:                          every batch: the per-batch law with the study
#:                          effect on depth removed, nested inside it.
DEPTH_GEN_MODES = ("empirical", "poisson", "poisson_global")


def depth_rate_index(model, s):
    """Index into ``depth_log_lambda``: the batch under "poisson", 0 under
    "poisson_global" (one shared rate)."""
    return s if model.depth_gen == "poisson" else torch.zeros_like(s)

#: Covariance shape of the ENCODER's approximate posterior q(u | x, s) (config
#: key ``enc_cov``).  The prior p(u) and the decoder are untouched by this; it is
#: purely how much of the posterior's shape the encoder is allowed to express.
#:   "diag"    (default) q = N(mu, diag(var))  -- the mean-field posterior every
#:             checkpoint so far was trained with.  Bit-identical when selected.
#:   "lowrank" q = N(mu, L L^T + diag(var)), L (B, latent_dim, r) amortized per
#:             sample, r = ``enc_cov_rank``.  Nests "diag" exactly at L = 0.
#:   "full"    q = N(mu, C C^T), C lower-triangular with diag = exp(logvar/2) and
#:             a free strictly-lower block.  Nests "diag" exactly at strict = 0.
ENC_COV_MODES = ("diag", "lowrank", "full")

#: u→z conditioners that are genuine cross-attention over the covariate
#: embedding.  The project default is "xattn1"; "mhattn" is the multi-head +
#: self-attention variant.  film/linear/mlp/attention remain available for
#: ablations via ``components.make_uz``.
XATTN_UZ_TYPES = ("xattn1", "mhattn")

# Optional stochastic batch random effect in latent space.  ``amortized`` is a
# proper conditional VAE latent: training samples from q(r | x,u,b), while
# generation samples from its matched p(r | u,b).  Keeping this distinct from
# the historical deterministic u->z residual makes the train/generate paths
# explicit and prevents an encoder-only residual from leaking into a PPC.
LATENT_BATCH_RE_MODES = ("none", "amortized")
LATENT_BATCH_RE_CONDITIONERS = ("mlp", "uz")


# ── conditioning stacks ───────────────────────────────────────────────────────

class _MLPStack(nn.Module):
    """Covariate-FREE Linear → LayerNorm → GELU → MLP residual.

    The decoder trunk for every model here (the decoder never sees s), and the
    encoder trunk when ``enc_cond="none"``.
    """

    def __init__(self, d_in, d_hidden, n_layers=1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hidden)
        self.norm = nn.LayerNorm(d_hidden)
        self.act  = nn.GELU()
        self.mlp  = MLP(d_hidden, d_hidden, n_hidden=d_hidden, n_layers=n_layers)

    def forward(self, x):
        h = self.act(self.norm(self.proj(x)))
        return h + self.mlp(h)


class _CovFiLMStack(nn.Module):
    """Linear → FiLM(covariate index s) → GELU → MLP residual.

    The MrVI-faithful encoder (``enc_cond="cov"``, the default): q(u | x, s)
    reads the covariate so u can be disentangled from it, mirroring MrVI's
    ``_EncoderXU`` (ConditionalNormalization on the sample).  Degrades to a plain
    covariate-agnostic transform when ``n_levels == 1``.
    """

    def __init__(self, d_in, d_hidden, n_levels, n_layers=1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hidden)
        self.film = ConditionalNormalization(d_hidden, max(n_levels, 1))
        self.act  = nn.GELU()
        self.mlp  = MLP(d_hidden, d_hidden, n_hidden=d_hidden, n_layers=n_layers)

    def forward(self, x, s):
        h = self.act(self.film(self.proj(x), s))
        return h + self.mlp(h)


def make_encoder(enc_cond, d_in, d_hidden, n_levels, n_layers):
    """Encoder trunk: FiLM on the covariate ("cov", default) or covariate-free
    ("none", so u is batch-free without the encoder ever seeing the batch)."""
    if enc_cond == "cov":
        return _CovFiLMStack(d_in, d_hidden, n_levels, n_layers)
    if enc_cond == "none":
        return _MLPStack(d_in, d_hidden, n_layers)
    raise ValueError(f"unknown enc_cond {enc_cond!r} (cov|none)")


# ── zero inflation ────────────────────────────────────────────────────────────

ZI_MODES = ("gate", "per_sample", "batch_wide", "batch_binom")
ZI_GATE_SOURCES = ("batch", "decoder")
ZI_OBJECTIVES = ("legacy_presence", "masked_multinomial")


def _zi_gate_mask(model, s, gate_logits, apply_gate):
    """Presence mask (B, K) for the zero-inflation gate, or None for "no gating".

    Single shared implementation for EVERY model that has a gate, so the three
    zi_modes stay consistent across likelihood families:

      "gate"        BOTH of the below at once, and the one to reach for by
                    default: the LEARNED per-sample Bernoulli AND the
                    deterministic batch-wide presence table.  They fix different
                    things and neither substitutes for the other -- the learned
                    gate sets how MANY taxa a sample carries (measured: it takes
                    LTN from 2.4x real richness to 1.09x), while the batch-wide
                    table guarantees a batch never emits a taxon it has never
                    observed (which the learned gate cannot express, since its
                    pi barely varies across batches -- sd 0.042).  A taxon must
                    survive both to be kept.
      "per_sample"  LEARNED pi(s, z, k) = sigmoid(_ZeroInflationGate(...));
                    Bernoulli per sample.  ``zi_gate_source='batch'`` is the
                    legacy batch-only special case; ``'decoder'`` additionally
                    conditions pi on the decoded latent representation. pi is
                    the STRUCTURAL-ZERO probability, so the taxon is kept with
                    probability (1-pi).
      "batch_wide"  DETERMINISTIC 0/1 lookup: was taxon k ever detected in batch
                    s (bundle["batch_taxon_present"]).  No draw, no parameters.
      "batch_binom" BINOMIAL batch-wide gate: keep taxon k with probability equal
                    to its EMPIRICAL detection frequency in batch s
                    (bundle["batch_taxon_prev"]).  Batch-wide like "batch_wide"
                    but stochastic per sample like "per_sample", with pi FIXED to
                    the empirical rate rather than learned — so it neither
                    saturates to a no-op the way "batch_wide" does on
                    few-batch cohorts, nor drifts upward into double-suppression
                    the way the learned gate does.

    The two fixed modes index the real batch even under ``unconditional_sn``:
    they are data-derived structural facts, not learned conditioning.
    """
    if not apply_gate:
        return None
    if model.zi_mode == "batch_wide":
        return model.batch_taxon_present[s]
    if model.zi_mode == "batch_binom":
        return torch.bernoulli(model.batch_taxon_prev[s])
    learned = (None if gate_logits is None            # no-op for gate-free models
               else 1.0 - torch.bernoulli(torch.sigmoid(gate_logits)))
    # The coherent masked-composition objective conditions the generative mask
    # on at least one surviving taxon. Match that distribution at generation
    # time by resampling only all-dead rows. (The legacy gate retains its former
    # _apply_zi_mask fallback exactly, preserving old checkpoints' behaviour.)
    if (learned is not None
            and getattr(model, "zi_objective", "legacy_presence") == "masked_multinomial"
            and model.zi_mode == "per_sample"):
        empty = learned.sum(dim=-1) == 0
        while bool(empty.any()):
            learned[empty] = 1.0 - torch.bernoulli(torch.sigmoid(gate_logits[empty]))
            empty = learned.sum(dim=-1) == 0
    if model.zi_mode == "gate":
        # both mechanisms; a taxon has to survive each. The batch-wide table is
        # indexed even under unconditional_sn (it is a data fact, not learned
        # conditioning), matching the standalone "batch_wide" branch above.
        present = model.batch_taxon_present[s]
        if learned is None:
            return present
        both = present * learned
        # If the two gates JOINTLY zero every taxon, fall back to the batch-wide
        # mask alone for that row. Without this, _apply_zi_mask's all-zero
        # fallback drops back to the fully UNGATED composition, which silently
        # breaks the "a batch never emits a taxon it has never observed"
        # guarantee on exactly those rows -- measured leaking 1.5e-2 of the mass
        # onto batch-absent taxa before this branch existed.
        return torch.where(both.sum(-1, keepdim=True) == 0, present, both)
    return learned


def _apply_zi_mask(props, mask):
    """Renormalise ``props`` under a presence ``mask``, falling back to the
    ungated row in the rare case the mask zeroes out every taxon."""
    if mask is None:
        return props
    masked = props * mask
    empty  = masked.sum(-1, keepdim=True) == 0               # rare all-zero row
    masked = torch.where(empty, props, masked)
    return masked / masked.sum(-1, keepdim=True)


def _fixed_gate_logits(model, s):
    """Gate logits for the FIXED (non-learned) batch-wide modes, so their
    legacy zero-inflation auxiliary enters through the same
    ``components.zero_inflated_presence_log_prob`` mixture the learned gate uses.

    pi(s,k) = P(structural zero) = 1 - prevalence(s,k), clamped away from {0,1}
    so the logit stays finite.  Returns None for modes with no fixed pi.
    """
    if model.zi_mode != "batch_binom":
        return None
    pi = (1.0 - model.batch_taxon_prev[s]).clamp(1e-6, 1 - 1e-6)
    return torch.log(pi) - torch.log1p(-pi)


class _GradReverse(torch.autograd.Function):
    """Gradient-reversal layer (Ganin & Lempitsky 2015): identity forward,
    negated-and-scaled gradient backward. The standard DANN mechanism for
    "penalize a discriminator's performance on this representation" as a
    SINGLE joint backward pass (one optimizer), rather than an alternating
    minimax -- the discriminator's own weights still get the true (unreversed)
    gradient of its own loss w.r.t. ITSELF; only the gradient flowing back
    INTO ``u`` is flipped, so the encoder is pushed to make batch harder to
    read from u while the discriminator keeps trying to get better at it."""

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)


class _BatchDiscriminator(nn.Module):
    """Small MLP classifier predicting the batch index from a latent vector.

    Used ONLY through ``u_adv_loss`` below, which routes ``u`` through
    ``grad_reverse`` first -- the discriminator itself is a perfectly ordinary
    classifier; the adversarial direction lives entirely in that gradient
    flip, not here."""

    def __init__(self, latent_dim, n_levels, hidden=64, n_layers=1):
        super().__init__()
        dims = [latent_dim] + [hidden] * n_layers + [n_levels]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, u):
        return self.net(u)


def u_adv_loss(model, u, s):
    """ABACO-style adversarial batch-invariance penalty on u (off by default,
    ``u_adv_weight=0``).

    Distinct from ``sn_head_loss`` in both TARGET and DIRECTION: sn_head reads
    ``eps`` and is added un-reversed, to RESIST eps collapse (make batch MORE
    predictable from the residual); this reads ``u`` -- the latent the
    project's conditioning contract already claims is batch-corrected "by
    construction" via the encoder FiLM + u->z residual design (see CLAUDE.md)
    -- through a gradient-reversal layer, to make batch actively LESS
    predictable from it. The two are complementary checks on opposite ends of
    the same u->z split, not variations of one mechanism.

    Motivation: that "by construction" guarantee is architectural, not
    enforced by the loss, and the dashboard's own classifier-test page
    documents cases where it does not hold in practice (e.g. LTN's u reads at
    13.5x chance on healthy_nonnewborn -- CLAUDE.md, "Why LTN is not the gold
    standard"). This penalty makes batch-invariance of u part of the training
    objective directly, for models/cohorts where the architecture alone is not
    enough.

    A prior adversarial-invariance mechanism (gradient-reversal on a
    decoder-conditioning latent) was archived with the retired
    batch_second_step design (CLAUDE.md, "What was archived") -- that one
    fought batch effects OUT of a covariate-conditioned decoder path this
    project no longer has; this one targets u under the CURRENT
    covariate-free-decoder contract and is a materially different mechanism,
    not a revival of the old one.

    Returns (weighted_term, ce, acc). ce/acc are of the DISCRIMINATOR's own
    (unreversed) predictive skill -- falling ce here would mean the penalty is
    failing to do its job, not succeeding; acc near chance is the target.
    """
    disc = getattr(model, "u_disc", None)
    if disc is None or s is None:
        zero = u.new_zeros(())
        return zero, zero, zero
    logits = disc(grad_reverse(u, model.u_adv_grl_lambda))
    ce  = F.cross_entropy(logits, s)
    acc = (logits.argmax(-1) == s).float().mean()
    return model.u_adv_weight * ce, ce.detach(), acc.detach()


class _ZeroInflationGate(nn.Module):
    """Per-taxon structural-zero gate ``pi(s, h_dec, k)``.

    ``decoder_dim=None`` retains the legacy batch-only gate: a taxon bias plus a
    per-batch embedding.  With ``decoder_dim`` the gate is instead a proper
    decoder head: its logits also depend on the per-sample decoder state
    ``h_dec = decoder(z)``.  In a one-study cohort this distinction is crucial:
    the legacy form has only one global vector whereas the decoder form varies
    with each sample's latent state.

    The gate is used only by learned ``per_sample`` / ``gate`` modes. Fixed
    batch modes remain data-derived and parameter-free.
    """

    def __init__(self, K, n_levels, decoder_dim=None):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(K))       # global per-taxon logit
        self.n_levels = max(int(n_levels), 1)
        self.decoder = (nn.Linear(decoder_dim, K, bias=False)
                        if decoder_dim is not None else None)
        if self.decoder is not None:
            # Start from the legacy global prevalence gate; the z-dependent
            # correction learns from data rather than being a random nuisance.
            nn.init.zeros_(self.decoder.weight)
        if self.n_levels > 1:
            self.cov = nn.Embedding(self.n_levels, K)
            nn.init.zeros_(self.cov.weight)
        else:
            self.cov = None

    def forward(self, s=None, decoder_state=None):
        if self.decoder is not None and decoder_state is None:
            raise ValueError("decoder-conditioned ZI gate needs decoder_state")
        if self.cov is None or s is None:
            logits = self.bias.unsqueeze(0)
        else:
            logits = self.bias + self.cov(s)
        if self.decoder is not None:
            logits = logits + self.decoder(decoder_state)
        return logits


# ── low-rank + diagonal Gaussian machinery ────────────────────────────────────

MIN_LOG_D = -6.0  # shared floor on diag(Sigma) = exp(log_d); see _PsiResidual._d

#: positivity floor for TreeRatioVAE's psi_dist="dirichlet"/FlatVAE's
#: logit_dist="dirichlet" concentration heads (dec_ab/dec_alpha), applied
#: after softplus -- same value and role as dm.py's own ``_EPS`` (TreeDMVAE/
#: FlatDMVAE), kept as a separate name since it lives in a different module.
_PSI_DIST_EPS = 1e-4


def emit_counts(model, props, depth):
    """Counts for a GENERATED or reconstructed composition.

    Normally a Multinomial(depth, props) draw (``sample_counts``). Under
    ``model.direct_compositions`` (config ``gen_direct_compositions``, set by
    ``loader.build_vae``) the composition itself is the sample: the returned
    "counts" are ``props * depth`` with no sampling, so every scorer's
    counts / counts.sum() is exactly ``props``. Generation only -- the training
    likelihood never routes through here.
    """
    if not getattr(model, "direct_compositions", False):
        return sample_counts(props, depth=depth)
    d = depth if torch.is_tensor(depth) else torch.tensor(float(depth))
    d = d.to(props)
    if d.dim() == 1:
        d = d.unsqueeze(-1)
    return props * d


def _lowrank_diag_kl(mu, logvar, L, d, n_dim):
    """KL( N(mu, diag(var)) || N(0, L L^T + diag(d)) ), PER ROW (B,).

    Closed form via the Woodbury identity / matrix determinant lemma for the
    low-rank-plus-diagonal prior covariance Sigma = D + L L^T (D = diag(d)):
      Sigma^-1   = D^-1 - D^-1 L (I_r + L^T D^-1 L)^-1 L^T D^-1
      det(Sigma) = det(D) * det(I_r + L^T D^-1 L)
    """
    var = logvar.exp()                                      # (B, n_dim)
    r   = L.shape[1]

    d_inv = 1.0 / d
    A  = L * d_inv.unsqueeze(-1)                              # D^-1 L   (n_dim, r)
    M  = torch.eye(r, device=L.device, dtype=L.dtype) + L.t() @ A  # (r, r)
    M_inv = torch.linalg.inv(M)

    AM = A @ M_inv                                            # (n_dim, r)
    diag_sigma_inv = d_inv - (A * AM).sum(-1)                 # diag(Sigma^-1)

    trace_term = (diag_sigma_inv.unsqueeze(0) * var).sum(-1)           # (B,)

    At_mu = mu @ A                                             # (B, r)
    quad  = ((mu ** 2) * d_inv.unsqueeze(0)).sum(-1) - (At_mu @ M_inv * At_mu).sum(-1)

    logdet_sigma_p = d.log().sum() + torch.logdet(M)
    logdet_sigma_q = logvar.sum(-1)                            # (B,)

    return 0.5 * (trace_term + quad - n_dim + logdet_sigma_p - logdet_sigma_q)


def _lowrank_diag_kl_batched(mu, logvar, L, d, stable=False):
    """KL( N(mu, diag(var)) || N(0, L L^T + diag(d)) ) with a PER-SAMPLE prior.

    Same Woodbury identity as ``_lowrank_diag_kl``, but L is (B, n, r) and d is
    (B, n) -- one covariance per row rather than one shared by the batch. This is
    what makes Sigma(z) possible: the decoder emits a covariance for every sample
    the way DM's decoder emits (a, b), instead of the covariance being a global
    nn.Parameter while only the mean is amortized.

    ``stable=True`` (HeteroLowRankCov.stable_f64, config ``hetero_f64``) computes
    the same quantity in float64 with a Cholesky factor of M = I + L^T D^-1 L,
    which is SPD. At full rank on HMC, L grows until M is too ill-conditioned for
    a float32 LU inverse (singular-pivot errors or NaN within ~8 epochs).
    """
    out_dtype = mu.dtype
    if stable:
        mu, logvar, L, d = mu.double(), logvar.double(), L.double(), d.double()
    var = logvar.exp()                                   # (B, n)
    B, n, r = L.shape
    d_inv = 1.0 / d                                      # (B, n)
    A = L * d_inv.unsqueeze(-1)                          # (B, n, r)
    eye = torch.eye(r, device=L.device, dtype=L.dtype).expand(B, r, r)
    M = eye + L.transpose(-2, -1) @ A                    # (B, r, r)
    if stable:
        C = torch.linalg.cholesky(M)
        M_inv = torch.cholesky_inverse(C)
        logdet_M = 2.0 * torch.log(torch.diagonal(C, dim1=-2, dim2=-1)).sum(-1)
    else:
        M_inv = torch.linalg.inv(M)
        logdet_M = torch.logdet(M)

    diag_sigma_inv = d_inv - (A * (A @ M_inv)).sum(-1)   # (B, n)
    trace_term = (diag_sigma_inv * var).sum(-1)          # (B,)

    At_mu = (mu.unsqueeze(1) @ A).squeeze(1)             # (B, r)
    quad = ((mu ** 2) * d_inv).sum(-1) \
        - ((At_mu.unsqueeze(1) @ M_inv).squeeze(1) * At_mu).sum(-1)

    logdet_p = d.log().sum(-1) + logdet_M                # (B,)
    return (0.5 * (trace_term + quad - n + logdet_p - logvar.sum(-1))).to(out_dtype)


class _GaussianRandomEffect(nn.Module):
    """Per-index latent r with q(r)=N(mu, sigma^2) (diagonal, mean-field per
    index) and a prior that is diag(tau^2) by default, or optionally low-rank +
    diagonal N(0, L L^T + diag(d)).

    Keyed by SUBJECT only (``sample_mode="mixed"``: a latent random intercept
    shared across an individual's repeated samples — the textbook linear-mixed-
    model treatment of longitudinal data). The BATCH random effect this class used to serve
    (``batch_mode="random_effect"``) is retired — batch is now the modelled
    covariate s_n, not a second-step correction.

    KL(q||prior) is summed over all indices and amortised over N in the ELBO.

    ``rank`` (default 0): diagonal-only prior.  ``rank>0`` gives the prior
    cross-dimension correlation.
    """

    def __init__(self, n_levels, d, rank: int = 0):
        super().__init__()
        self.mean   = nn.Embedding(n_levels, d)
        self.logvar = nn.Embedding(n_levels, d)
        nn.init.zeros_(self.mean.weight)
        nn.init.constant_(self.logvar.weight, -4.0)        # start near-deterministic
        self.rank = rank
        self.d_dim = d
        if rank > 0:
            self.L     = nn.Parameter(torch.randn(d, rank) * 0.01)  # see _PsiResidual.L
            self.log_d = nn.Parameter(torch.zeros(d))
        else:
            self.prior_logsigma = nn.Parameter(torch.zeros(d))  # log tau

    def _prior_d(self):
        return self.log_d.clamp(min=MIN_LOG_D).exp()

    def sample(self, idx):
        m, lv = self.mean(idx), self.logvar(idx)
        return m + torch.exp(0.5 * lv) * torch.randn_like(m)

    def mean_of(self, idx):
        return self.mean(idx)

    def sample_prior(self, n, device):
        """Draw r ~ prior (population draw; generation marginalised over the
        random effect)."""
        if self.rank > 0:
            w_r = torch.randn(n, self.rank, device=device)
            w_k = torch.randn(n, self.d_dim, device=device)
            return w_r @ self.L.t() + w_k * self._prior_d().sqrt()
        return torch.exp(self.prior_logsigma) * torch.randn(
            n, self.mean.embedding_dim, device=device)

    def kl_total(self):
        """Sum_i KL(N(mu_i,sigma_i^2) || prior) over all indices and dims."""
        m, lv = self.mean.weight, self.logvar.weight
        if self.rank > 0:
            return _lowrank_diag_kl(m, lv, self.L, self._prior_d(), self.d_dim).sum()
        ps    = self.prior_logsigma                         # (d,)
        tau2  = torch.exp(2.0 * ps)
        kl = ps - 0.5 * lv + (lv.exp() + m ** 2) / (2.0 * tau2) - 0.5
        return kl.sum()


def branch_scale_from(branch_length: "torch.Tensor", power: float = 1.0) -> "torch.Tensor":
    """Mean-normalize a per-node branch-length tensor into a prior-variance scale
    factor, so a node's baseline prior variance is proportional to how long ago
    its split occurred (Brownian-motion-style intuition), while the overall
    magnitude stays calibrated to scale 1.0.  Shared by ``_PsiResidual`` (LTN) and
    ``TreeDMVAE`` (DTM) so both use identical normalization.

    power (default 1.0, linear): long branch lengths cluster near the tree ROOT
    (deepest, highest-impact splits), so power=1.0 was empirically found to inject
    disproportionate noise there and badly corrupt generation fidelity.  power<1
    (e.g. 0.25) compresses the dynamic range while preserving the same monotonic
    short-branch-tighter / long-branch-looser ordering.
    """
    scale = (branch_length / branch_length.mean()).clamp_min(1e-3)
    return scale ** power


class _PsiResidual(nn.Module):
    """Explicit residual noise eps directly in (K-1)-dim psi-space (LTN paper,
    Wang, Mao & Ma, arXiv 2106.15051: psi_i(A) = ... + eps_i(A),
    eps_i(A) ~ N(0, sigma_eps^2(A))).

    An amortized mean-field posterior q(eps|x) = N(mu(h), diag(sigma^2(h))) read
    off the encoder hidden state h, with a GLOBAL (shared across samples)
    low-rank-plus-diagonal prior p(eps) = N(0, Sigma), Sigma = L L^T + diag(d).
    The rank-r factor L lets eps carry the cross-node correlation ("potentially
    correlated noise" in the paper) a purely diagonal sigma_eps^2(A) cannot.
    """

    def __init__(self, n_nodes: int, hidden: int, rank: int = 8,
                 branch_length: "torch.Tensor | None" = None,
                 branch_length_power: float = 1.0):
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
        self.log_d = nn.Parameter(torch.zeros(n_nodes))
        if branch_length is not None:
            self.register_buffer(
                "branch_scale", branch_scale_from(branch_length, power=branch_length_power))
        else:
            self.branch_scale = None

    def _d(self):
        """diag(Sigma) = exp(log_d), floored at exp(MIN_LOG_D), optionally scaled
        by branch length. Unfloored, a directly optimized Gaussian log_prob()
        can drive log_d toward -inf to fit training points
        ~exactly, making d_inv=1/d explode on the next off-distribution batch."""
        d = self.log_d.clamp(min=MIN_LOG_D).exp()
        if self.branch_scale is not None:
            d = d * self.branch_scale
        return d

    def posterior(self, h):
        return self.mu_head(h), self.logvar_head(h)

    @staticmethod
    def sample(mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def sample_prior(self, n: int, device, cond=None):
        """Draw eps ~ N(0, L L^T + diag(d)) via eps = L @ w_r + sqrt(d) * w_K."""
        w_r = torch.randn(n, self.rank, device=device)
        w_k = torch.randn(n, self.n_nodes, device=device)
        return w_r @ self.L.t() + w_k * self._d().sqrt()

    def kl(self, mu, logvar, cond=None):
        """KL( N(mu, diag(var)) || N(0, L L^T + diag(d)) ), mean over the batch.
        ``cond`` is accepted and IGNORED: this prior is homoscedastic, so every
        sample shares one Sigma. See HeteroLowRankCov for the Sigma(z) version."""
        return _lowrank_diag_kl(mu, logvar, self.L, self._d(), self.n_nodes).mean()

    def penalty(self):
        """MAP/prior term on the covariance parameters themselves.

        Zero here: the low-rank prior carries no L1 shrinkage (its regulariser is
        the KL plus the optional isotropy term). Present so every member of the
        psi-residual family has the same interface -- see ``make_psi_residual``.
        """
        return self.log_d.new_zeros(())

    def isotropy_penalty(self):
        """Push L's spectrum FLAT without touching its magnitude.

        Measured problem: trained unconstrained, a rank-32 L collapses to ~7
        effective directions (top singular value alone carrying 34% of the
        variance, top-5 59%). eps is then a large shift along a few correlated
        axes rather than the many-small-dimension structure real psi has -- so
        adding it CONCENTRATES the variance spectrum and the effective rank of
        generated psi goes DOWN (measured 12.3 -> 12.0) even though per-node
        variance goes up. Nothing in the ELBO rewards spreading variance across
        the r available directions, so it doesn't.

        Penalty: ||G - t*I||_F^2 / (r * t^2) with G = L^T L and t = tr(G)/r, i.e.
        squared distance from the nearest ISOTROPIC gram matrix of the same
        trace. Dividing by t^2 makes it SCALE-FREE -- scaling L by c scales both
        numerator and denominator by c^4 -- so it shapes the spectrum and never
        fights the magnitude, which the KL term is already responsible for.
        0 when L's columns are orthogonal with equal norms.
        """
        G = self.L.t() @ self.L                                  # (r, r)
        r = G.shape[0]
        t = G.diagonal().sum() / r
        eye = torch.eye(r, device=G.device, dtype=G.dtype)
        return (G - t * eye).pow(2).sum() / (r * t.pow(2).clamp_min(1e-12))

    def log_prob(self, x, mu):
        """log N(x; mu, Sigma), Sigma = L L^T + diag(d) — the same Woodbury
        machinery as kl(), reusable for a direct Gaussian log-density."""
        d = self._d()                                          # (n_nodes,)
        L = self.L                                             # (n_nodes, r)
        r = L.shape[1]

        d_inv = 1.0 / d
        A = L * d_inv.unsqueeze(-1)
        M = torch.eye(r, device=L.device, dtype=L.dtype) + L.t() @ A
        M_inv = torch.linalg.inv(M)

        e = x - mu                                             # (B, n_nodes)
        Ae = e @ A                                              # (B, r)
        quad = (e.pow(2) * d_inv.unsqueeze(0)).sum(-1) - (Ae @ M_inv * Ae).sum(-1)

        logdet_sigma = d.log().sum() + torch.logdet(M)
        return -0.5 * (quad + logdet_sigma + self.n_nodes * math.log(2 * math.pi))


PSI_COV_MODES = ("diag", "lowrank", "glasso", "full")
#: floor on the Cholesky factor's diagonal, so logdet(Omega) = 2*sum(log diag A)
#: stays finite and Omega stays strictly positive definite.
CHOL_DIAG_FLOOR = 1e-3
#: softplus^-1(1.0): initialises A = I, i.e. Omega = Sigma = I.
_SOFTPLUS_INV_ONE = 0.5413248546129181


class _NodeResidualBase(nn.Module):
    """Amortized mean-field posterior q(eps | x) = N(mu(h), diag(var(h))) over the
    (K-1) node log-odds, shared by both covariance variants.

    Only the PRIOR differs between subclasses — ``kl``, ``sample_prior`` and
    ``penalty`` — so the encoder-side heads live here once.
    """

    def __init__(self, n_nodes: int, hidden: int):
        super().__init__()
        self.n_nodes = n_nodes
        self.mu_head = nn.Linear(hidden, n_nodes)
        self.logvar_head = nn.Linear(hidden, n_nodes)
        nn.init.zeros_(self.mu_head.weight); nn.init.zeros_(self.mu_head.bias)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, -4.0)   # start near-deterministic

    def posterior(self, h):
        return self.mu_head(h), self.logvar_head(h)

    @staticmethod
    def sample(mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def penalty(self):
        """Prior/MAP term on the covariance parameters themselves (0 by default)."""
        return self.mu_head.bias.new_zeros(())


class ZeroResidual(nn.Module):
    """eps == 0 exactly: no output residual (``psi_cov``/``logit_cov``/
    ``phi_cov`` = "none").

    The deterministic-decoder ablation: the composition (LN, LTN) or the log
    rates (PLN) are then a deterministic function of z, and the only noise
    after the latent is count sampling. It keeps the residual INTERFACE
    (posterior / sample / sample_prior / kl / penalty) so every family runs its
    usual code with eps identically zero. No parameters; posterior variance
    is a point mass (log-variance -30), the KL and the penalty are 0.
    """

    POINT_LOGVAR = -30.0

    def __init__(self, n_nodes: int):
        super().__init__()
        self.n_nodes = n_nodes

    def posterior(self, h):
        mu = h.new_zeros(h.shape[0], self.n_nodes)
        return mu, torch.full_like(mu, self.POINT_LOGVAR)

    def sample(self, mu, logvar):
        return torch.zeros_like(mu)

    def sample_prior(self, n: int, device, cond=None):
        return torch.zeros(n, self.n_nodes, device=device)

    def kl(self, mu, logvar, cond=None):
        return mu.new_zeros(())

    def penalty(self):
        return torch.zeros(())


class DiagNodeCov(_NodeResidualBase):
    """Sigma = diag(d): the log-odds at different splits are INDEPENDENT.

    K-1 free scalars for the whole covariance — the same budget the paper faults
    DTM for (sec 2.2) — which makes this the honest "light" control for the
    glasso variant rather than a strawman: it keeps LTN's Gaussian psi and its
    per-node dispersion (so it can still generate zeros through cross-sample
    variability, sec 2.4) and gives up only the cross-node correlation.
    """

    def __init__(self, n_nodes: int, hidden: int):
        super().__init__(n_nodes, hidden)
        self.log_d = nn.Parameter(torch.zeros(n_nodes))

    def _d(self):
        # Floored for the same reason _PsiResidual floors its own: an
        # unconstrained log_d can be driven to -inf to fit training points
        # exactly, and 1/d then explodes on the next batch.
        return self.log_d.clamp(min=MIN_LOG_D).exp()

    def kl(self, mu, logvar, cond=None):
        """KL( N(mu, diag(var)) || N(0, diag(d)) ), mean over the batch."""
        d = self._d()
        var = logvar.exp()
        return 0.5 * ((var / d).sum(-1) + (mu.pow(2) / d).sum(-1)
                      - self.n_nodes + d.log().sum() - logvar.sum(-1)).mean()

    def sample_prior(self, n: int, device, cond=None):
        return torch.randn(n, self.n_nodes, device=device) * self._d().sqrt()


class GLassoNodeCov(_NodeResidualBase):
    """Full MVN prior on eps, parameterized by the PRECISION's Cholesky factor.

        Omega = A A^T,  A lower-triangular with softplus-positive diagonal
        Sigma = Omega^-1

    Parameterizing the precision rather than the covariance is what makes the
    paper's prior expressible: the graphical lasso (Wang 2012, adopted in sec 3.1)
    shrinks entries of OMEGA toward zero, and omega_jj' = 0 is conditional
    independence of nodes j and j' — a statement with no simple counterpart in
    Sigma's entries.  It also makes every quantity the ELBO needs cheap and exact
    (no inverse, no Cholesky solve): the KL touches only diag(A A^T), ||A^T mu||^2
    and sum(log diag A).

    The strictly-lower triangle is ZERO-initialised, so training starts exactly at
    ``DiagNodeCov`` and grows correlation only where the data pays for it.  That
    is safe here even though ``_PsiResidual`` documents the opposite for its
    low-rank L: L enters that KL only through L L^T, so its gradient vanishes
    identically at L=0 and the zero is a permanent fixed point.  Here the
    quadratic term ||A^T mu||^2 gives d/dA_ij = 2 * A_jj * mu_j * mu_i at A_ij=0 —
    the empirical cross-covariance of the posterior means, exactly the signal the
    off-diagonals should pick up.  That vanishes on the very first step only
    because ``mu_head`` is zero-initialised (so mu = 0 there); once mu_head takes
    one step it is nonzero, which is a transient and not a fixed point.
    """

    def __init__(self, n_nodes: int, hidden: int, glasso_lambda: float = 10.0):
        super().__init__(n_nodes, hidden)
        self.glasso_lambda = float(glasso_lambda)
        self.raw_diag = nn.Parameter(torch.full((n_nodes,), _SOFTPLUS_INV_ONE))
        self.lower = nn.Parameter(torch.zeros(n_nodes, n_nodes))

    def chol_precision(self):
        """A, the lower-triangular Cholesky factor of Omega."""
        A = torch.tril(self.lower, diagonal=-1)
        return A + torch.diag(F.softplus(self.raw_diag) + CHOL_DIAG_FLOOR)

    def precision(self):
        A = self.chol_precision()
        return A @ A.t()

    def kl(self, mu, logvar, cond=None):
        """KL( N(mu, diag(var)) || N(0, Omega^-1) ), mean over the batch."""
        A = self.chol_precision()
        var = logvar.exp()
        trace = (A.pow(2).sum(-1).unsqueeze(0) * var).sum(-1)   # tr(Omega diag(var))
        quad = (mu @ A).pow(2).sum(-1)                          # mu^T Omega mu
        logdet_omega = 2.0 * A.diagonal().log().sum()
        return 0.5 * (trace + quad - self.n_nodes
                      - logdet_omega - logvar.sum(-1)).mean()

    def sample_prior(self, n: int, device, cond=None):
        """eps ~ N(0, Omega^-1) by solving A^T eps = w, w ~ N(0, I): then
        Cov(eps) = A^-T A^-1 = (A A^T)^-1 = Omega^-1."""
        A = self.chol_precision()
        w = torch.randn(n, self.n_nodes, device=device, dtype=A.dtype)
        return torch.linalg.solve_triangular(A.t(), w.t(), upper=True).t()

    def penalty(self):
        """Negative log of Wang (2012)'s graphical-lasso prior on Omega, dropping
        the Omega-free normalising constant:

            p(Omega|lam) ∝ prod_{j<j'} DE(omega_jj' | lam) * prod_j EXP(omega_jj | lam/2)
            -log p       =  lam * sum_{j<j'} |omega_jj'|  +  (lam/2) * sum_j omega_jj

        The positive-definiteness indicator 1{Omega in M+} is enforced by
        construction (Omega = A A^T with a floored positive diagonal), not by the
        penalty.  The off-diagonal sum uses half the full matrix because Omega is
        symmetric.  ``LTNCovVAE.elbo`` amortises this over the training-set size,
        which is what makes ``glasso_lambda`` comparable across cohorts: the prior
        is added once to the total log-likelihood over all N samples, so the
        per-sample objective carries 1/N of it.
        """
        omega = self.precision()
        diag = omega.diagonal()
        off_abs = omega.abs().sum() - diag.abs().sum()
        return self.glasso_lambda * (0.5 * off_abs + 0.5 * diag.sum())


class HeteroLowRankCov(_NodeResidualBase):
    """Sigma(z) = L(z) L(z)^T + diag(d(z)): the covariance DECODED PER SAMPLE.

    Every other prior in this module is homoscedastic -- one Sigma shared by the
    whole cohort, while only the mean mu_psi = dec_psi(dec(z)) is amortized. That
    asymmetry is not in the data, it is an artefact of following the paper's
    ``psi ~ MVN(mu, Sigma)`` (Eq. 2, a single population Sigma) inside a VAE. DM
    and DTM have never had it: ``dec_ab(dec(z))`` emits BOTH Beta parameters per
    sample, so their dispersion is input-dependent (measured cross-sample
    sd/mean 0.776). This class removes the asymmetry, so an LTN-vs-DM comparison
    is finally between two heteroscedastic models.

    Low-rank + diagonal rather than a full per-sample Cholesky: the head emits
    n_nodes*(rank+1) values instead of n_nodes^2/2 (1,332 vs 11,026 at K=149),
    and it mirrors the paper's own latent-factor relaxation (sec 3.1, Eq. 4:
    psi_i = ... + lambda^T x_i + eps_i).

    INITIALISATION -- the log-d block is zero (so d(z) = 1 and the diagonal
    starts isotropic and well-conditioned), but the L block must NOT be. L enters
    ``kl()`` only through L L^T -- every term of the Woodbury KL is degree >=2 in
    L -- so dKL/dL vanishes IDENTICALLY at L = 0. Zero-initialising the L rows of
    ``prior_head`` (weight AND bias) therefore makes L(z) == 0 a permanent fixed
    point of gradient descent: the low-rank factor can never leave it, Sigma(z)
    silently degenerates to diag(d(z)), and the class stops being the thing it
    exists to be. That was the shipped behaviour until 2026-08-23; a fitted
    vatanen run had mean|L| = max|L| = 0.0 exactly, and its generative
    p(eps|z) spread variance near-isotropically (effective rank 14.1 of 15)
    against an aggregate-posterior residual with real low-dimensional structure
    (effective rank 8.7, top-3 eigenvalues = 58% of the variance).

    So the L block gets a small random init instead, exactly as the global
    ``_PsiResidual`` already does and for the same reason. The weight's std is
    scaled by 1/sqrt(dec_hidden) so the resulting entries of L(z) are ~
    ``init_scale`` regardless of decoder width; the bias gets ``init_scale``
    directly, which keeps L(z) nonzero even if the decoder trunk emitted an
    all-zero hidden state. At init the low-rank contribution to Sigma is
    O(rank * init_scale^2) ~ 1e-4 * rank against a diagonal of 1, i.e. Sigma(z)
    is still isotropic to within a rounding error -- the symmetry is broken, not
    the conditioning.

    ``GLassoNodeCov`` zero-inits its off-diagonals safely and documents why: its
    KL carries the term ||A^T mu||^2, which is only degree 1 in the
    off-diagonals, so their gradient is nonzero as soon as mu is. There is no
    such first-order term here.
    """

    #: std of the L-block init; see the initialisation note above.
    L_INIT_SCALE = 0.01

    def __init__(self, n_nodes: int, hidden: int, dec_hidden: int, rank: int = 8,
                 init_scale: float | None = None):
        super().__init__(n_nodes, hidden)
        self.rank = rank
        self.prior_head = nn.Linear(dec_hidden, n_nodes * (rank + 1))
        nn.init.zeros_(self.prior_head.weight)
        nn.init.zeros_(self.prior_head.bias)
        # Break the L = 0 fixed point. Rows [:n_nodes*rank] of the head are L(z)
        # (see prior_params); rows [n_nodes*rank:] are log d(z) and stay at zero.
        scale = self.L_INIT_SCALE if init_scale is None else float(init_scale)
        nr = n_nodes * rank
        if nr and scale:
            with torch.no_grad():
                self.prior_head.weight[:nr].normal_(
                    0.0, scale / math.sqrt(dec_hidden))
                self.prior_head.bias[:nr].normal_(0.0, scale)

    def prior_params(self, cond):
        """(L, d) for each row of ``cond`` (the decoder hidden state h(z))."""
        raw = self.prior_head(cond)
        nr = self.n_nodes * self.rank
        # rank=0 (the diag arm) needs the batch size taken from `raw`, not
        # inferred: reshape(-1, n, 0) is ambiguous when the slice is empty.
        L = raw[..., :nr].reshape(raw.shape[0], self.n_nodes, self.rank)
        log_d = raw[..., nr:]
        return L, log_d.clamp(min=MIN_LOG_D).exp()

    def kl(self, mu, logvar, cond=None):
        if cond is None:
            raise ValueError(
                "psi_hetero: Sigma is a function of z, so kl() needs the decoder "
                "hidden state. Call decode(..., return_hidden=True) first.")
        L, d = self.prior_params(cond)
        return _lowrank_diag_kl_batched(mu, logvar, L, d,
                                        stable=getattr(self, "stable_f64", False)).mean()

    def sample_prior(self, n: int, device, cond=None):
        if cond is None:
            raise ValueError("psi_hetero: sample_prior needs the decoder hidden state.")
        L, d = self.prior_params(cond)
        w_r = torch.randn(L.shape[0], self.rank, device=device, dtype=L.dtype)
        w_k = torch.randn(L.shape[0], self.n_nodes, device=device, dtype=L.dtype)
        return (L @ w_r.unsqueeze(-1)).squeeze(-1) + w_k * d.sqrt()


class _ConditionalOutputCov(nn.Module):
    """Sigma_out(cond) = L(cond) L(cond)^T + diag(d(cond)): the covariance of
    the FINAL, two-stage draw of the model's output (psi in log-odds space for
    TreeRatioVAE's ``psi_dist="gaussian"``, or the flat logit vector for
    FlatVAE's ``logit_dist="gaussian"``).

    Why this exists, and why it is a SEPARATE class from ``HeteroLowRankCov``
    rather than a reuse of it: TreeRatioVAE's ``eps`` (``psi_residual``) is a
    genuine variational latent — it has an amortized posterior q(eps|x), a
    prior p(eps|z) [or p(eps) if homoscedastic], and its own KL term in the
    ELBO, so a fixed realized value of it is exactly what makes
    ``psi = mu_psi(z) + eps`` deterministic once (z, eps) are both known (the
    original design this class exists to change). This module has NONE of
    that: it has no posterior, no prior/KL of its own, and no amortized
    inference network. It is the stochastic DECODER's own output noise —
    structurally the same role TreeDMVAE's ``theta ~ Beta(a(z), b(z))`` plays
    for the Dirichlet-tree family — not a second latent variable. Concretely:
    ``eps`` (if ``psi_dist="gaussian"`` and ``psi_explicit_effects=True``)
    keeps its exact existing role and, when ``psi_eps_to_mlp=True``, ALSO
    becomes part of the conditioning vector ``cond`` this class reads its
    (L, d) off of — but the actual psi/logit SAMPLE drawn here uses genuinely
    FRESH reparameterization noise (``w_r``, ``w_k`` below), independent of
    whatever noise realized ``eps``. That is what keeps the final draw random
    even conditional on a fixed (z, eps) pair, which is the whole point of
    the two-stage design (see model.py's TreeRatioVAE/FlatVAE ``psi_dist``/
    ``logit_dist`` docstrings for the full picture).

    INITIALISATION. ``HeteroLowRankCov`` documents at length why ITS ``L``
    block must be small-random rather than zero: its ``L`` only ever appears
    inside a KL divergence, so every term is degree >= 2 in ``L`` and
    dKL/dL is IDENTICALLY ZERO at ``L = 0`` — a permanent fixed point under
    gradient descent (this bit the codebase once already, see that class's
    docstring). That specific failure mode does NOT apply here: this
    module's ``L`` only ever appears inside the RECONSTRUCTION likelihood
    (``ltn_log_likelihood`` / the flat multinomial NLL), via the reparameterized
    sample ``psi = mean + L @ w_r + sqrt(d) * w_k`` — a LINEAR (degree-1)
    function of ``L`` — so d(loss)/d(L) at ``L = 0`` is
    ``d(loss)/d(psi) (outer) w_r``, which is generically nonzero as soon as
    there is any reconstruction gradient at all (and different batch rows
    draw independent ``w_r``, so there is no symmetric fixed point across the
    rank dimension either). Zero-init would therefore likely be safe here —
    but it is kept small-random anyway, matching ``HeteroLowRankCov``'s
    ``L_INIT_SCALE``/init-scaling approach, purely for consistency with the
    rest of this covariance family rather than out of necessity.
    """

    #: same role/value as HeteroLowRankCov.L_INIT_SCALE; see the docstring above.
    L_INIT_SCALE = 0.01

    def __init__(self, n_out: int, cond_dim: int, rank: int = 8,
                 init_scale: float | None = None):
        super().__init__()
        self.n_out = n_out
        self.rank = rank
        self.head = nn.Linear(cond_dim, n_out * (rank + 1))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        scale = self.L_INIT_SCALE if init_scale is None else float(init_scale)
        nr = n_out * rank
        if nr and scale:
            with torch.no_grad():
                self.head.weight[:nr].normal_(0.0, scale / math.sqrt(cond_dim))
                self.head.bias[:nr].normal_(0.0, scale)

    def prior_params(self, cond):
        """(L, d) for each row of ``cond`` — the conditioning vector, e.g. the
        decoder hidden state ``h_dec = self.dec(z)``, optionally concatenated
        with the realized ``eps`` when the caller's ``*_eps_to_mlp`` flag is
        on."""
        raw = self.head(cond)
        nr = self.n_out * self.rank
        L = raw[..., :nr].reshape(raw.shape[0], self.n_out, self.rank)
        log_d = raw[..., nr:]
        return L, log_d.clamp(min=MIN_LOG_D).exp()

    def sample(self, cond, mean):
        """Draw ONE fresh sample ``mean + L(cond) @ w_r + sqrt(d(cond)) * w_k``,
        ``w_r``/``w_k`` iid standard normal — the actual two-stage psi/logit
        draw. Called on every forward pass, training included (this is the
        model's stochastic decoder, not an inference-time-only mechanism)."""
        L, d = self.prior_params(cond)
        n = cond.shape[0]
        w_r = torch.randn(n, self.rank, device=cond.device, dtype=cond.dtype)
        w_k = torch.randn(n, self.n_out, device=cond.device, dtype=cond.dtype)
        return mean + (L @ w_r.unsqueeze(-1)).squeeze(-1) + w_k * d.sqrt()


def make_node_cov(psi_cov: str, n_nodes: int, hidden: int, glasso_lambda: float,
                  rank: int = 8):
    """The covariance parameterizations available to the DEDICATED explicit-
    residual classes (LTNCovVAE / LNCovVAE).

    ``"lowrank"`` delegates to the same ``_PsiResidual`` ``make_psi_residual``
    uses, so LTN and LN can be swept over the IDENTICAL four covariance shapes
    (diag / lowrank / full / glasso) on one class each.  Without it the low-rank
    arm was reachable only through ``TreeRatioVAE(psi_explicit_effects=True)``
    for the tree family and not at all for the flat one, which would have forced
    an LN-vs-LTN covariance comparison to change model CLASS along the way.
    """
    if psi_cov == "lowrank":
        return _PsiResidual(n_nodes, hidden, rank=rank)
    if psi_cov == "diag":
        return DiagNodeCov(n_nodes, hidden)
    if psi_cov == "glasso":
        return GLassoNodeCov(n_nodes, hidden, glasso_lambda=glasso_lambda)
    if psi_cov == "full":
        # SAME parameterization as glasso with the L1 term switched off. Named
        # separately because "full" and "glasso" are the same model class at
        # lambda=0 vs lambda>0 -- calling that out in the config beats leaving a
        # reader to infer it from a hyperparameter.
        return GLassoNodeCov(n_nodes, hidden, glasso_lambda=0.0)
    raise ValueError(f"psi_cov must be one of {PSI_COV_MODES}, got {psi_cov!r}")


def make_psi_residual(psi_cov, n_nodes, hidden, rank=8, glasso_lambda=10.0,
                      branch_length=None, branch_length_power=1.0):
    """The psi-space residual eps ~ N(0, Sigma), by covariance parameterization.

    One factory so TreeRatioVAE can offer the whole family off a single config
    key instead of it living in a separate model class:

      "lowrank" (default)  Sigma = L L^T + diag(d), rank `psi_noise_rank`.
                           The ORIGINAL psi_explicit_effects behaviour; keeps
                           every existing checkpoint loadable (params L/log_d)
                           and is the only mode that also offers a branch-length
                           prior, log_prob() and the isotropy penalty.
      "diag"               Sigma = diag(d): independent splits, K-1 scalars --
                           DTM's own covariance budget with a Gaussian instead of
                           a Beta. NOTE this is numerically identical to
                           "lowrank" at rank=0 (asserted in
                           tests/test_likelihoods.py); it exists as a named mode
                           so configs can say what they mean.
      "glasso"             Omega = A A^T, a FULL precision matrix, plus Wang
                           (2012)'s graphical-lasso L1 shrinkage returned by
                           .penalty(). ~K^2/2 params.

    All three expose posterior/sample/sample_prior/kl/penalty, so the caller does
    not branch on the mode.

      "none"               eps == 0 (ZeroResidual): the deterministic-decoder
                           ablation, psi = mu(z) exactly.
    """
    if psi_cov == "none":
        if branch_length is not None:
            raise ValueError("branch_length_prior has no meaning without a residual")
        return ZeroResidual(n_nodes)
    if psi_cov in (None, "lowrank"):
        return _PsiResidual(n_nodes, hidden, rank=rank,
                            branch_length=branch_length,
                            branch_length_power=branch_length_power)
    if branch_length is not None:
        raise ValueError(
            f"branch_length_prior is only implemented for psi_cov='lowrank'; "
            f"got psi_cov={psi_cov!r}, where it would be a silent no-op.")
    return make_node_cov(psi_cov, n_nodes, hidden, glasso_lambda)

# ── shared ELBO pieces ────────────────────────────────────────────────────────

def uz_z_and_penalty(uz, pz_scale, u, s):
    """MrVI-faithful u→z decomposition + the latent-deviation penalty.

    Mirrors YosefLab/mrvi for the deterministic map: z_det = z_base + eps
    (eps = the uz module's covariate-specific residual), with prior
    peps = N(0, exp(pz_scale)) on eps and penalty
    ``kl_z = -peps.log_prob(eps).sum(-1)`` (summed over latent dims, averaged over
    rows).  Whether that penalty enters the objective is the ``loss_mode`` switch
    (see ``assemble_loss``); it is ALWAYS computed, so ``kl_z``/``zu_penalty``
    stay comparable as diagnostics between the two modes.

    ``pz_scale`` is FIXED by default (mrvi's ``learn_z_u_prior_scale=False``): a
    constant-width prior regularises eps toward a fixed scale without forcing it
    to zero.  A LEARNED scale lets the optimiser shrink the prior and eps to 0
    together — as both -> 0, -log_prob(eps; 0, scale) -> -inf, an unbounded free
    reduction in loss.  That joint collapse is invisible to an eps/prior RATIO
    check (it stays ~1 throughout) and only shows up as both curves drifting to 0
    over many epochs.  Fixed pz_scale removes the failure mode entirely.

    Returns (z_det, kl_z, eps_sqnorm, eps).  An optional stochastic latent batch
    random effect is added by ``_CovVAEBase._apply_latent_batch_re`` afterwards
    and has its own matched q/p KL.  When uz is inactive (None / s is None):
    z_det = u and every penalty term is 0.
    """
    if uz is None or s is None:
        zero = u.new_zeros(())
        return u, zero, zero, u                    # eps=u (unused; head off too)
    z_base, eps = uz(u, s)
    z = z_base + eps
    peps = torch.distributions.Normal(torch.zeros_like(pz_scale), torch.exp(pz_scale))
    kl_z = -peps.log_prob(eps).sum(-1).mean()
    return z, kl_z, eps.pow(2).sum(-1).mean(), eps


def assemble_loss(model, recon, kl_u, kl_subj, kl_z, beta, extra=None):
    """The objective, dispatched on ``model.loss_mode`` (see LOSS_MODES).

    With beta_scope="u", beta multiplies only kl_u; subject, output,
    conditional-map KLs and the optional MrVI penalty keep their own weights.
    beta_scope="joint" reproduces historical checkpoint objectives.
    """
    scope = getattr(model, "beta_scope", "joint")
    if scope not in ("u", "joint"):
        raise ValueError(f"unknown beta_scope={scope!r}")
    # Old checkpoints retain their recorded joint weighting. New training
    # defaults to u-only: likelihood-level variational KLs keep unit weight.
    aux_weight = beta if scope == "joint" else 1.0
    loss = recon + beta * kl_u + aux_weight * kl_subj
    if extra is not None:
        loss = loss + aux_weight * extra
    if model.loss_mode == "elbo_mrvi":
        loss = loss + aux_weight * model.kl_z_weight * kl_z
    return loss


def diag_dict(loss, recon_abund, recon_pres, kl_u, kl_subj, kl_z,
              zu_penalty, pz_scale, ref, kl_eps=None, kl_batch_re=None,
              batch_re_sqnorm=None, sn_ce=None, sn_acc=None,
              u_adv_ce=None, u_adv_acc=None, depth_nll=None,
              depth_recon=None, depth_kl=None, depth_sigma=None):
    """The per-epoch diagnostic record every model returns from ``elbo``.

    ``ref`` is any tensor on the right device, used to materialise zeros for the
    terms a given model does not have.  Keys match ``train_treevae.run_epoch``'s
    accumulator exactly.
    """
    zero = ref.new_zeros(())

    def det(x):
        return x.detach() if torch.is_tensor(x) else (zero if x is None else x)

    return {
        "loss":        loss.detach(),
        "recon":       det(recon_abund) + det(recon_pres),
        "recon_abund": det(recon_abund),
        "recon_pres":  det(recon_pres),
        "kl":          det(kl_u),
        "kl_subj":     det(kl_subj),
        "kl_z":        det(kl_z),
        "kl_eps":      det(kl_eps),
        "kl_batch_re": det(kl_batch_re),
        "batch_re_sqnorm": det(batch_re_sqnorm),
        "zu_penalty":  det(zu_penalty),
        "zu_prior":    (torch.exp(2 * pz_scale).sum().detach()
                        if pz_scale is not None else zero),
        "sn_ce":       det(sn_ce),
        "sn_acc":      det(sn_acc),
        "u_adv_ce":    det(u_adv_ce),
        "u_adv_acc":   det(u_adv_acc),
        # UNSCALED negative depth objective. For PLN this is the scalar
        # Poisson-lognormal negative ELBO; for depth_gen="poisson" it is the
        # Poisson NLL; under the empirical default it is 0.
        "depth_nll":   det(depth_nll),
        "depth_recon": det(depth_recon),
        "depth_kl":    det(depth_kl),
        "depth_sigma": det(depth_sigma),
    }


def depth_loss(model, counts, s, z=None, recon_w=None):
    """Depth contribution and diagnostics.

    Returns ``(term, nll, recon, kl, sigma)``. The final three entries are
    nonzero only for the Poisson-lognormal family.

    THREE cases, dispatched here so no ``elbo`` has to branch on them:

    * the model carries a ``total`` head -- the Poisson-root LN/LTN aliases in
      pln.py, where N is part of the LIKELIHOOD:
      the negative scalar variational bound for
      ``phi_0|z ~ Normal(mu_0(z), sigma_0^2)`` and
      ``N|phi_0 ~ Poisson(exp(phi_0))``, per sample, UNSCALED. It is not
      rescaled the way the ``depth_gen`` term below is, because it is not
      separable: phi_0's head shares the decoder trunk with the composition,
      so a rescaling would change the model rather than just the step size.
    * ``depth_gen == "poisson"`` -- the per-batch ablation described below.
    * otherwise (the ``"empirical"`` default) -- exactly 0.

    Under ``depth_gen="poisson"`` the joint factorises as
    ``p(x, N | z, b) = p(N | b) p(x | N, z)``, and N is OBSERVED, so the depth
    model contributes one additive term that touches ``depth_log_lambda`` and
    nothing else:

        nll = -log Poisson(N_n ; lambda_{b_n})
            = lambda_b - N_n log lambda_b + log Gamma(N_n + 1)

    ``term`` is that same quantity rescaled by the fixed constant
    ``1/depth_ref`` (see _init_common for why); because the term is separable in
    lambda, the rescaling cannot move lambda_hat.  ``nll`` is the UNSCALED value,
    computed in float64 -- at N ~ 4e7 the lgamma is ~7e8 and float32 carries only
    ~7 significant digits, which is not enough to compare two depth models by.

    Poisson is deliberately a strong assumption (Var = E), so on real cohorts it
    is the RESTRICTIVE alternative to the empirical bootstrap rather than a
    drop-in replacement for it -- which is the comparison it exists to support.
    """
    total = getattr(model, "total", None)
    if total is not None:
        per_row, recon_row, kl_row = total.variational_nll(
            counts.sum(-1), model.dec(z))
        nll = w_mean(per_row, recon_w)
        recon = w_mean(recon_row, recon_w)
        kl = w_mean(kl_row, recon_w)
        return (nll, nll.detach().double(), recon.detach().double(),
                kl.detach().double(), total.prior_sigma().detach().double())
    if model.depth_log_lambda is None or s is None:
        zero = counts.new_zeros(())
        return zero, zero, zero, zero, zero
    N = counts.sum(-1)
    log_lam = model.depth_log_lambda[depth_rate_index(model, s)]
    nll = (log_lam.exp() - N * log_lam + torch.lgamma(N.double() + 1.0).float()).mean()
    zero = counts.new_zeros(())
    return nll / model.depth_ref, nll.detach().double(), zero, zero, zero


def sn_head_loss(model, eps, s):
    """Optional supervised covariate head: CE(head(eps), s), eps = z - z_base.

    Off by default (``sn_head_weight=0``).  When on, it resists eps collapse —
    whenever the MrVI penalty shrinks the covariate residual, CE rises and pulls
    it back — so the batch effect stays identifiable in the latent.  Predicting
    from eps rather than z matters: z is trivially predictable whenever the
    encoder conditions on s.  Returns (weighted_term, ce, acc)."""
    head = getattr(model, "sn_head", None)
    if head is None or s is None:
        zero = eps.new_zeros(())
        return zero, zero, zero
    logits = head(eps)
    ce  = F.cross_entropy(logits, s)
    acc = (logits.argmax(-1) == s).float().mean()
    return model.sn_head_weight * ce, ce.detach(), acc.detach()


def moe_shared_u(model, mu, logvar, subj, factor=None):
    """Longitudinal mixture-of-experts latent draw.

    For an individual n with T_n repeated samples, the posterior is the uniform
    mixture q(u_n) = (1/T_n) sum_t q(u_n | x_nt, s_nt) and a SINGLE u_n is drawn
    and shared across all T_n observations.  We sample that mixture by
    reparameterising each row's own posterior and then, per subject, selecting one
    row uniformly at random (the chosen expert) and broadcasting its draw to all
    of the subject's rows.  Reconstruction gradients therefore flow to the
    selected expert; the per-row KL (computed in full over the batch) trains every
    expert.

    Returns (u, recon_w): ``recon_w`` (B,) = 1/T_n is the per-row reconstruction
    reweight that prevents gradient amplification from the T_n rows sharing one
    draw.  Falls back to the plain i.i.d. draw (recon_w=None) when
    sample_mode != "moe" or no subject vector is supplied — and, since singletons
    have T_n=1, MoE reduces EXACTLY to i.i.d. when every sample is its own
    subject.
    """
    u = model._reparam_q(mu, logvar, factor)
    if getattr(model, "sample_mode", "iid") != "moe" or subj is None:
        return u, None
    uniq, inv, counts = torch.unique(subj, return_inverse=True, return_counts=True)
    T_row = counts[inv].to(mu.dtype)                       # (B,) samples per subject
    key   = torch.rand(subj.shape[0], device=subj.device)
    order = torch.argsort(key)                             # ascending → larger key wins
    rep_of_subj = torch.empty(uniq.shape[0], dtype=torch.long, device=subj.device)
    rep_of_subj[inv[order]] = order
    return u[rep_of_subj[inv]], 1.0 / T_row


def w_mean(x, w):
    """Batch mean of per-row terms, optionally reweighted (sum w*x / B); plain
    .mean() when w is None.  ``w`` is the MoE 1/T_n reconstruction reweight."""
    return x.mean() if w is None else (x * w).sum() / x.shape[0]


def zi_recon_term(counts, props, gate_logits, recon_w):
    """Zero-inflation mixture reconstruction term, shared by every gated model's
    ``elbo()`` (TreeRatioVAE, FlatVAE, TreeDMVAE, and covariance variants).

    ``props`` is the caller's own deterministic composition estimate, already
    computed from its decoded parameters (psi for the tree-ratio models, the
    Beta/Dirichlet MEAN for the conjugate ones). This preserves the historical
    taxon-wise ZI *auxiliary* on top of ``recon_abund``. It does not define a
    coherent mask-and-renormalise likelihood; TreeRatioVAE's opt-in
    ``zi_objective='masked_multinomial'`` replaces this path with the exact
    marginal of that sampler.

    ``gate_logits`` must already be resolved by the caller (the learned
    per_sample gate, or ``_fixed_gate_logits`` for the batch_binom fallback —
    callers may intentionally omit it, so this function does not apply it
    itself). None means "no
    gate applies here" and returns a zero term.
    """
    if gate_logits is None:
        return counts.new_zeros(())
    zi_loglik = zero_inflated_presence_log_prob(counts, props, gate_logits)
    return w_mean(-zi_loglik, recon_w)


def dirichlet_multinomial_log_prob(counts, alpha):
    """Dirichlet--Multinomial log kernel, summed over taxa.

    The multinomial coefficient is constant in ``alpha`` and omitted, matching
    the tree Beta--Binomial likelihood's convention (``betabinom_tree_loglik``,
    tree.py). This keeps the flat DM likelihood numerically comparable with the
    rest of the VAE objective.

    Lives here (rather than in dm.py, which is where it was originally
    written) because it is a flat, tree-agnostic function needed by TWO
    callers: ``FlatDMVAE.elbo`` (dm.py) and, as of the ``logit_dist="dirichlet"``
    branch below, ``FlatVAE.elbo`` itself (this file). dm.py already imports
    FROM model.py (TreeDMVAE/FlatDMVAE subclass TreeRatioVAE/FlatVAE), so
    keeping the shared function here avoids a circular import the other
    direction would create; dm.py re-imports it under its original name for
    backward-compat of anything that imported it from there.
    """
    alpha0 = alpha.sum(-1)
    total = counts.sum(-1)
    return (torch.lgamma(alpha0) - torch.lgamma(total + alpha0)
            + (torch.lgamma(counts + alpha) - torch.lgamma(alpha)).sum(-1))


def kl_u_gaussian(mu, logvar, free_bits: float = 0.0):
    """KL(q(u)‖N(0,1)) per sample, with the DM family's optional per-dimension
    floor (CLAUDE.md's "free_bits" section).

    ``free_bits=0`` (LTN/LN's default) is a plain sum; ``free_bits>0``
    (TreeDMVAE) clamps each dimension's
    contribution from below, so a dimension already collapsed under the floor
    stops being rewarded for collapsing further — see dm.py's TreeDMVAE
    docstring for why the conjugate likelihoods need this and the others don't.
    """
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    if free_bits > 0:
        kl_per_dim = kl_per_dim.clamp(min=free_bits)
    return kl_per_dim.sum(dim=-1).mean()


U_PRIOR_TYPES = ("standard", "learned_gaussian", "learned_mog",
                 "dirichlet", "learned_dirichlet")

#: The two Dirichlet arms replace the LATENT ITSELF, not just the prior density.
#: Everything else in U_PRIOR_TYPES keeps u in R^L with a Gaussian q; these put u
#: on the simplex with a Dirichlet q, so the variational family changes with the
#: prior. Kept in the same config key because the sweep asks one question -- what
#: p(u) is generation sampled from -- and a Dirichlet prior is only meaningful
#: with a Dirichlet q (a Gaussian q has support off the simplex, where the
#: Dirichlet density is zero and the KL is infinite).
DIRICHLET_U_PRIORS = ("dirichlet", "learned_dirichlet")


class DirichletLatent(nn.Module):
    """Simplex-valued ``u`` with a Dirichlet posterior and prior.

        q(u | x, s) = Dir(alpha(x, s)),    p(u) = Dir(alpha_0)

    ``alpha(x, s)`` comes from its own encoder head, so the Gaussian mu/logvar
    heads stay unused on this path. ``alpha_0`` is either FIXED at one -- the
    uniform distribution on the simplex, the Dirichlet analogue of N(0, I) --
    or learned, in which case the prior can concentrate on the region the
    aggregate posterior actually occupies. Learned alpha_0 is stored as a log,
    so it stays positive without a constraint.

    WHY THIS IS A DIFFERENT EXPERIMENT FROM ``learned_gaussian``. The Gaussian
    arms keep a latent whose support is all of R^L and ask whether a better
    density over it helps. Here the latent's support IS the simplex, which is
    the space the decoded composition lives on, so a prior draw cannot land
    somewhere the decoder never saw in the way an off-manifold Gaussian draw
    can. The cost is that u is bounded and sums to one, so it carries scale
    information only through its shape.

    The KL is analytic (``torch.distributions.kl_divergence`` for two
    Dirichlets) and the draw is reparameterised: ``Dirichlet.rsample`` uses
    implicit reparameterisation, so gradients reach ``alpha``.
    """

    #: alpha is softplus'd and floored: alpha -> 0 makes the draw a corner of the
    #: simplex and the digamma terms in the KL diverge.
    MIN_CONCENTRATION = 1e-2

    def __init__(self, hidden_dim: int, latent_dim: int, learned: bool = False,
                 max_concentration: float = 1e4):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.learned = bool(learned)
        self.max_concentration = float(max_concentration)
        self.alpha_head = nn.Linear(hidden_dim, latent_dim)
        # Zero init => softplus(0) = log 2 ~ 0.69 per coordinate at step 0, a mild
        # posterior near the uniform one rather than a corner of the simplex.
        nn.init.zeros_(self.alpha_head.weight)
        nn.init.zeros_(self.alpha_head.bias)
        if learned:
            self.log_alpha0 = nn.Parameter(torch.zeros(latent_dim))
        else:
            # Dir(1, ..., 1): uniform on the simplex, no free parameters, and
            # registered as a buffer so it moves with .to(device) and appears in
            # the state dict for reload symmetry with the learned arm.
            self.register_buffer("alpha0_fixed", torch.ones(latent_dim))

    # ── parameters ───────────────────────────────────────────────────────────
    def prior_concentration(self) -> torch.Tensor:
        if self.learned:
            return self.log_alpha0.exp().clamp(self.MIN_CONCENTRATION,
                                               self.max_concentration)
        return self.alpha0_fixed

    def concentration(self, h: torch.Tensor) -> torch.Tensor:
        """Posterior alpha(x, s) from the encoder hidden state."""
        return (F.softplus(self.alpha_head(h))
                .clamp(self.MIN_CONCENTRATION, self.max_concentration))

    # ── the three hooks the shared scaffold needs ────────────────────────────
    def rsample(self, alpha: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Dirichlet(alpha).rsample()

    def kl(self, alpha: torch.Tensor) -> torch.Tensor:
        """Analytic KL( Dir(alpha) || Dir(alpha_0) ), averaged over the batch."""
        q = torch.distributions.Dirichlet(alpha)
        p = torch.distributions.Dirichlet(
            self.prior_concentration().expand_as(alpha))
        return torch.distributions.kl_divergence(q, p).mean()

    @torch.no_grad()
    def sample(self, n: int, device) -> torch.Tensor:
        alpha = self.prior_concentration().to(device).expand(n, self.latent_dim)
        return torch.distributions.Dirichlet(alpha).sample()

    def mean_and_logvar(self, alpha: torch.Tensor):
        """The Dirichlet's own mean and log variance, per coordinate.

        Reported through ``encode()`` so every consumer that expects a posterior
        summary -- the study/phenotype probes, the latent plots, the dashboard --
        keeps working and reads the right moments, rather than the unused
        Gaussian heads.
        """
        total = alpha.sum(-1, keepdim=True)
        mean = alpha / total
        var = mean * (1.0 - mean) / (total + 1.0)
        return mean, var.clamp_min(1e-12).log()


class LearnedGaussianPrior(nn.Module):
    """Learned diagonal Gaussian / Gaussian-mixture prior for ``u``.

    This is the small, optional counterpart of MrVI's learned diagonal MoG
    prior: a one-component model is an estimated Gaussian and multiple
    components form a learned MoG.  Parameters start close to ``N(0, I)`` so
    selecting the option changes capacity, not the initial scale.  The standard
    normal remains the default and creates no extra parameters.
    """

    def __init__(self, latent_dim: int, n_components: int = 1,
                 min_logvar: float = -8.0):
        super().__init__()
        if n_components < 1:
            raise ValueError("u_prior_components must be >= 1")
        self.n_components = int(n_components)
        self.min_logvar = float(min_logvar)
        loc = torch.zeros(self.n_components, latent_dim)
        if self.n_components > 1:
            loc.normal_(std=0.01)  # break otherwise exact MoG component symmetry
        self.loc = nn.Parameter(loc)
        self.logvar = nn.Parameter(torch.zeros(self.n_components, latent_dim))
        self.logits = nn.Parameter(torch.zeros(self.n_components))

    def params(self):
        return self.loc, self.logvar.clamp_min(self.min_logvar)

    def log_prob(self, u):
        loc, logvar = self.params()
        delta = u.unsqueeze(1) - loc.unsqueeze(0)
        log_component = (-0.5 * (math.log(2 * math.pi) + logvar.unsqueeze(0)
                                 + delta.pow(2) / logvar.exp().unsqueeze(0))).sum(-1)
        return torch.logsumexp(log_component + F.log_softmax(self.logits, dim=0), dim=1)

    def kl(self, mu, logvar, u):
        """``KL(q(u|x) || p(u))``; analytic for one Gaussian, MC for a MoG."""
        p_loc, p_logvar = self.params()
        if self.n_components == 1:
            term = (p_logvar[0] - logvar
                    + (logvar.exp() + (mu - p_loc[0]).pow(2)) / p_logvar[0].exp()
                    - 1.0)
            return 0.5 * term.sum(dim=-1).mean()
        log_q = (-0.5 * (math.log(2 * math.pi) + logvar
                         + (u - mu).pow(2) / logvar.exp())).sum(dim=-1)
        return (log_q - self.log_prob(u)).mean()

    @torch.no_grad()
    def sample(self, n: int):
        loc, logvar = self.params()
        if self.n_components == 1:
            component = torch.zeros(n, dtype=torch.long, device=loc.device)
        else:
            component = torch.distributions.Categorical(logits=self.logits).sample((n,))
        mean, lv = loc[component], logvar[component]
        return mean + torch.exp(0.5 * lv) * torch.randn_like(mean)


def add_subject_re(model, z, subj):
    """Mixed-effects longitudinal term (sample_mode="mixed"): add the per-subject
    random intercept r_n to the latent z, shared across an individual's repeated
    samples.  Returns (z+r, kl_total); the caller amortises the KL over N.  No-op
    (z, None) when the model has no subject random effect."""
    re = getattr(model, "subj_re", None)
    if re is None or subj is None:
        return z, None
    return z + re.sample(subj), re.kl_total()


def gen_subject_re(model, z, n, device):
    """Generation-time subject random effect: add a population draw r ~ N(0,
    tau^2) (marginalising over individuals).  No-op without a subject RE."""
    re = getattr(model, "subj_re", None)
    return z if re is None else z + re.sample_prior(n, device)


@torch.no_grad()
def covariate_effect_matrix(model, n_draw: int = 256, seed: int = 0):
    """(n_levels, d) signature of each batch's effect on the latent, model-agnostic.

    The replacement for the retired per-batch random-effect means: since the batch
    now acts through the u→z residual eps = z − z_base, a batch's signature is the
    MEAN eps it induces, averaged over prior draws u ~ N(0, I). Models with a
    plain additive ``cov_effect`` embedding return that embedding directly.

    Returns None for unconditional models, which have no covariate effect.
    """
    cov_emb = getattr(model, "cov_effect", None)
    if cov_emb is not None:
        return cov_emb.weight.detach().cpu()
    uz = getattr(model, "uz", None)
    if uz is None:
        return None
    device = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.randn(n_draw, model.latent_dim, generator=g).to(device)
    rows = []
    for b in range(model.n_levels):
        s = torch.full((n_draw,), b, dtype=torch.long, device=device)
        _z_base, eps = uz(u, s)
        rows.append(eps.mean(0).cpu())
    return torch.stack(rows)


def amortise(kl_raw, n_train, counts):
    """Amortise a global (per-index) KL over the training-set size."""
    if kl_raw is None:
        return counts.new_zeros(())
    denom = float(n_train) if n_train else float(counts.shape[0])
    return kl_raw / denom


class _AmortizedBatchRandomEffect(nn.Module):
    """A conditional diagonal-Gaussian latent random effect.

    The effect is deliberately a *separate* latent from the deterministic
    MrVI-style u->z mapping::

        p(r | u,b)       = N(mu_p(u,b), diag(var_p(u,b)))
        q(r | x,u,b)     = N(mu_q(h(x,b),u,b), diag(var_q(x,u,b)))
        z                = z_deterministic(u,b) + r

    Thus posterior reconstruction can use q's mean/sample, whereas unconditional
    or VAMP generation uses p.  A diagonal Gaussian is still an MVN; keeping its
    covariance diagonal at z avoids adding a second, poorly identified full
    covariance on top of LTN's optional psi-space covariance.  The ``uz``
    conditioner option makes p(r|u,b) itself use the existing cross-attention
    u/b machinery (e.g. ``uz_type='mhattn'``); ``mlp`` is the lighter default.
    """

    def __init__(self, latent_dim, encoder_hidden, n_levels, hidden=64,
                 n_layers=1, embed_dim=16, conditioner="mlp", uz_type="xattn1",
                 uz_kwargs=None, init_logvar=-4.0):
        super().__init__()
        if conditioner not in LATENT_BATCH_RE_CONDITIONERS:
            raise ValueError(
                "latent_batch_re_conditioner must be one of "
                f"{LATENT_BATCH_RE_CONDITIONERS}, got {conditioner!r}")
        self.latent_dim = int(latent_dim)
        self.conditioner = conditioner
        width = max(1, int(hidden))
        depth = max(1, int(n_layers))
        if conditioner == "mlp":
            self.batch_emb = nn.Embedding(n_levels, int(embed_dim))
            nn.init.normal_(self.batch_emb.weight, std=0.02)
            prior_in = latent_dim + int(embed_dim)
            posterior_in = encoder_hidden + prior_in
            self.prior_uz = None
        else:
            # Reuse exactly the established MLP/cross-attention family for the
            # generative p(r|u,b) context.  q additionally sees h(x,b).
            self.batch_emb = None
            self.prior_uz = make_uz(uz_type, L=latent_dim, n_samples=n_levels,
                                    L_u=latent_dim, uz_kwargs=uz_kwargs)
            prior_in = latent_dim
            posterior_in = encoder_hidden + latent_dim
        self.prior_head = MLP(prior_in, 2 * latent_dim, n_hidden=width,
                              n_layers=depth)
        self.posterior_head = MLP(posterior_in, 2 * latent_dim, n_hidden=width,
                                  n_layers=depth)
        self._initialise_head(self.prior_head, init_logvar)
        self._initialise_head(self.posterior_head, init_logvar)

    def _initialise_head(self, head, init_logvar):
        # Start q and p at the same small, centred normal so the new mode does
        # not begin with an arbitrary batch displacement or an initial KL spike.
        nn.init.zeros_(head.out.weight)
        with torch.no_grad():
            head.out.bias[:self.latent_dim].zero_()
            head.out.bias[self.latent_dim:].fill_(float(init_logvar))

    def _prior_context(self, u, s):
        if self.conditioner == "mlp":
            return torch.cat([u, self.batch_emb(s)], dim=-1)
        z_base, delta = self.prior_uz(u, s)
        return z_base + delta

    def _params(self, head, context):
        mean, logvar = head(context).chunk(2, dim=-1)
        # This is a numerical guard only.  It prevents one bad minibatch from
        # producing an infinite conditional-Gaussian KL, without forcing a
        # material variance floor in the fitted regime.
        return mean, logvar.clamp(min=-10.0, max=6.0)

    def prior(self, u, s):
        return self._params(self.prior_head, self._prior_context(u, s))

    def posterior(self, h, u, s):
        if h is None:
            raise ValueError("q(r|x,u,b) needs encoder hidden state h")
        context = self._prior_context(u, s)
        return self._params(self.posterior_head, torch.cat([h, context], dim=-1))

    @staticmethod
    def sample(mean, logvar):
        return mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)

    @staticmethod
    def kl(q_mean, q_logvar, p_mean, p_logvar):
        """Mean KL[q(r|x,u,b) || p(r|u,b)] for diagonal MVNs."""
        q_var, p_var = q_logvar.exp(), p_logvar.exp()
        return 0.5 * (p_logvar - q_logvar
                      + (q_var + (q_mean - p_mean).pow(2)) / p_var - 1.0).sum(-1).mean()


# ── models ────────────────────────────────────────────────────────────────────

class _CovVAEBase(nn.Module):
    """Shared scaffold for TreeRatioVAE / FlatVAE and their likelihood variants.

    Holds everything that does not depend on the likelihood head: the covariate
    bookkeeping, the encoder, the u→z module, the zero-inflation gate, the
    covariate-free decoder trunk, and the two loss modes.
    """

    #: this family HAS an encoder, so mode="vamp" is genuinely honoured.
    supports_vamp = True

    def _init_common(
        self,
        K, n_batches, latent_dim, hidden, n_layers, count_depth,
        feature_dim,                    # encoder input width (n_nodes or K)
        unconditional=False,
        uz_type="xattn1",
        enc_cond="cov",
        loss_mode="elbo",
        kl_z_weight=1.0,
        zu_prior_scale=0.0,
        learn_zu_prior_scale=False,
        sn_head_weight=0.0,
        # ABACO-style adversarial batch-invariance penalty on u -- see
        # u_adv_loss's docstring. Off by default (weight=0), bit-identical to
        # before this existed: no discriminator module, no extra parameters,
        # no extra loss term.
        u_adv_weight=0.0,
        u_adv_hidden=64,
        u_adv_n_layers=1,
        u_adv_grl_lambda=1.0,
        sample_mode="iid",
        n_subjects=0,
        zero_inflated=True,
        zi_mode="per_sample",
        zi_gate_source="batch",
        zi_objective="legacy_presence",
        zi_max_states=65_536,
        batch_taxon_present=None,
        batch_taxon_prev=None,
        batch_depth_pool=None,
        batch_depth_pool_n=None,
        depth_gen="empirical",
        # "LN/LTN with a Poisson start": give the model a generative log-normal
        # Poisson head for the TOTAL count N, leaving the composition half
        # untouched.  Off by default, so every existing checkpoint is
        # bit-identical (no ``total.*`` weights, no depth term).  See
        # ``depth.PoissonTotal`` for why this is an ABLATION and not PLN.
        poisson_depth=False,
        init_log_rate=0.0,
        enc_cov="diag",
        enc_cov_rank=4,
        uz_kwargs=None,
        u_min_logvar=float("-inf"),
        latent_batch_re_mode="none",
        latent_batch_re_hidden=64,
        latent_batch_re_layers=1,
        latent_batch_re_embed_dim=16,
        latent_batch_re_conditioner="mlp",
        latent_batch_re_init_logvar=-4.0,
        u_prior="standard",
        u_prior_components=8,
        u_prior_min_logvar=-8.0,
    ):
        assert loss_mode in LOSS_MODES, f"loss_mode must be one of {LOSS_MODES}"
        assert sample_mode in ("iid", "moe", "mixed")
        assert zi_mode in ZI_MODES
        assert zi_gate_source in ZI_GATE_SOURCES
        assert zi_objective in ZI_OBJECTIVES
        assert enc_cond in ("cov", "none")
        if latent_batch_re_mode not in LATENT_BATCH_RE_MODES:
            raise ValueError("latent_batch_re_mode must be one of "
                             f"{LATENT_BATCH_RE_MODES}, got {latent_batch_re_mode!r}")
        if zi_objective == "masked_multinomial":
            if zi_mode != "per_sample":
                raise ValueError(
                    "zi_objective='masked_multinomial' currently requires "
                    "zi_mode='per_sample'; fixed batch modes retain their "
                    "legacy deterministic semantics.")
            if zi_gate_source != "decoder":
                raise ValueError(
                    "zi_objective='masked_multinomial' requires "
                    "zi_gate_source='decoder', so the structural-zero process "
                    "can vary with z.")

        if isinstance(count_depth, str) and count_depth not in REAL_DEPTH_MODES:
            raise ValueError(
                f"count_depth must be an int or one of the real-depth sentinels "
                f"{REAL_DEPTH_MODES}, got {count_depth!r}")
        if depth_gen not in DEPTH_GEN_MODES:
            raise ValueError(
                f"depth_gen must be one of {DEPTH_GEN_MODES}, got {depth_gen!r}")
        self.K            = K
        self.n_batches    = n_batches
        self.latent_dim   = latent_dim
        self.count_depth  = count_depth
        self.loss_mode    = loss_mode
        self.kl_z_weight  = kl_z_weight
        self.sn_head_weight = sn_head_weight
        self.u_adv_weight = float(u_adv_weight)
        self.u_adv_grl_lambda = float(u_adv_grl_lambda)
        self.sample_mode  = sample_mode
        self.uz_type      = uz_type
        self.latent_batch_re_mode = latent_batch_re_mode
        self.zi_mode      = zi_mode
        self.zi_gate_source = zi_gate_source
        self.zi_objective = zi_objective
        self.zi_max_states = int(zi_max_states)
        self.unconditional = bool(unconditional)
        # number of levels the LEARNED conditioning sees (1 == unconditional)
        self.n_levels = 1 if self.unconditional else int(n_batches)
        self.enc_cond = "none" if self.n_levels <= 1 else enc_cond

        # ---- the optional fitted prior on u (moved here 2026-09-12) ----------
        # This used to live on TreeRatioVAE alone, and loader.model_extras only
        # forwarded it for model_type == "tree". The effect was that a config
        # asking for a learned/MoG prior on ANY other family had the key
        # SILENTLY DROPPED and trained an ordinary N(0, I) run under a name
        # claiming otherwise -- the same class of no-op that `phi_hetero` would
        # have been. Section 3.3.3 compares priors ACROSS likelihoods, so the
        # prior has to belong to the shared scaffold, like u itself does.
        # Defaults are "standard", so every existing checkpoint is untouched.
        if u_prior not in U_PRIOR_TYPES:
            raise ValueError(f"u_prior must be one of {U_PRIOR_TYPES}, got {u_prior!r}")
        if u_prior != "standard" and getattr(self, "free_bits", 0.0):
            # Defensive only: the subclasses set self.free_bits at different
            # points relative to this call (TreeRatioVAE before, TreeDMVAE
            # after), so this cannot be the sole guard. loader.build_vae checks
            # the config directly, which is what actually fires for a sweep.
            raise ValueError(
                "free_bits is only defined for the factorised standard-normal "
                "prior. Set free_bits=0 when using a learned Gaussian/MoG prior.")
        self.u_prior_type = u_prior
        self.u_dirichlet = None
        if u_prior in DIRICHLET_U_PRIORS:
            # The simplex arms replace the latent, so they build their own
            # encoder head instead of a density over the Gaussian one. hidden is
            # the encoder's output width, the same state enc_mu/enc_logvar read.
            self.u_dirichlet = DirichletLatent(
                hidden, latent_dim, learned=(u_prior == "learned_dirichlet"))
            self.u_prior = None
        else:
            n_prior_components = (1 if u_prior == "learned_gaussian"
                                  else u_prior_components)
            self.u_prior = (None if u_prior == "standard" else LearnedGaussianPrior(
                latent_dim, n_components=n_prior_components,
                min_logvar=u_prior_min_logvar))

        # data-derived structural-absence tables (zi_mode batch_wide/batch_binom).
        # persistent=False: they are recomputed from the bundle at load time.
        self.register_buffer(
            "batch_taxon_present",
            (batch_taxon_present if batch_taxon_present is not None
             else torch.ones(n_batches, K)).float(), persistent=False)
        self.register_buffer(
            "batch_taxon_prev",
            (batch_taxon_prev if batch_taxon_prev is not None
             else torch.ones(n_batches, K)).float(), persistent=False)

        # Real per-sample sequencing depth (N_n), grouped by batch, for
        # count_depth="n_reads" GENERATION only (reconstruction instead reuses
        # the input row's own depth — see _resolve_depth). Ragged per batch, so
        # stored dense-padded + a per-batch valid-count so sampling never reads
        # the padding: idx = randint(0, batch_depth_pool_n[b]) always lands in
        # the real region regardless of what occupies the pad columns.
        # persistent=False like the tables above: rebuilt from the bundle, never
        # from a checkpoint, so this is a no-op for every model that isn't
        # count_depth="n_reads" (i.e. every checkpoint on disk before this).
        self.register_buffer(
            "batch_depth_pool",
            (batch_depth_pool if batch_depth_pool is not None
             else torch.zeros(n_batches, 1)).float(), persistent=False)
        self.register_buffer(
            "batch_depth_pool_n",
            (batch_depth_pool_n if batch_depth_pool_n is not None
             else torch.ones(n_batches, dtype=torch.long)).long(), persistent=False)
        if isinstance(count_depth, str) and batch_depth_pool_n is None:
            raise ValueError(
                f"count_depth={count_depth!r} needs a real batch_depth_pool/"
                "batch_depth_pool_n from the bundle (build_dataset's 'n_reads' "
                "path, or build_hmc_dataset's 'observed' path) — got neither.")

        # ── the generative model of the sequencing depth N ────────────────────
        # "empirical" is the data-derived default and adds nothing: N is
        # bootstrapped from the target batch's real depths in _resolve_depth.
        # "poisson" makes N a MODELLED quantity, N ~ Poisson(lambda_b), whose
        # per-batch rate is estimated jointly with everything else (see
        # depth_loss).  Requires real per-sample depths, because a fixed
        # count_depth means every row was already resampled to one number and
        # there is no depth distribution left to estimate.
        self.depth_gen = depth_gen
        self.depth_log_lambda = None
        if depth_gen in ("poisson", "poisson_global"):
            if not isinstance(count_depth, str):
                raise ValueError(
                    f"depth_gen={depth_gen!r} needs real per-sample depths "
                    f"(count_depth one of {REAL_DEPTH_MODES}); with a fixed "
                    f"count_depth={count_depth} every row carries the same N by "
                    "construction, so there is no depth distribution to fit.")
            # Init at the GLOBAL mean real depth, identical for every level, so
            # the per-batch rates are genuinely estimated from the objective
            # rather than read off the answer at construction time.
            pool_mean = float(
                (batch_depth_pool.sum() / batch_depth_pool_n.sum().clamp_min(1)).clamp_min(1.0))
            n_rates = n_batches if depth_gen == "poisson" else 1
            self.depth_log_lambda = nn.Parameter(
                torch.full((n_rates,), float(torch.log(torch.tensor(pool_mean)))))
            # A FIXED positive rescaling of the depth NLL.  lambda appears in no
            # other term, so scaling its objective by a constant leaves the
            # estimate lambda_hat exactly unchanged -- but it keeps d/dlog_lambda
            # = (lambda - N)/ref at O(1) instead of O(1e7), which matters because
            # train_treevae clips the GLOBAL gradient norm to 5.0: an unscaled
            # depth term would consume the entire budget and crush every other
            # gradient to ~0.  The UNSCALED nll is what gets reported.
            self.register_buffer("depth_ref", torch.tensor(pool_mean),
                                 persistent=False)

        # ── the "Poisson start" ablation: a MODELLED total ────────────────────
        # phi_0 | z ~ N(mu_0(z), sigma_0^2), N | phi_0 ~ Poisson(exp(phi_0)),
        # trained by the scalar variational bound in depth.PoissonTotal and
        # picked up automatically by depth_loss() (which dispatches on the
        # presence of ``self.total``) and by _resolve_depth() below.  This is
        # NOT the PLN model -- phi_0 is a free scalar latent rather than
        # log sum_k exp(phi_k) of a jointly Gaussian K-vector of log rates --
        # which is exactly why it is a one-factor ablation OF LN/LTN and lives
        # here instead of in pln.py.
        self.total = None
        if poisson_depth:
            if depth_gen != "empirical":
                raise ValueError(
                    f"poisson_depth=True already models N from z; "
                    f"depth_gen={depth_gen!r} would add a SECOND Poisson term "
                    "on the same observed N. Leave depth_gen at 'empirical'.")
            self.total = PoissonTotal(hidden, init_log_rate=init_log_rate)

        self.enc = make_encoder(self.enc_cond, feature_dim, hidden,
                                self.n_levels, n_layers)
        self.dec = _MLPStack(latent_dim, hidden, n_layers)     # COVARIATE-FREE

        # u→z: the covariate (batch) effect on the latent. Cross-attention by
        # default; identity when unconditional.
        self.uz = (make_uz(uz_type, L=latent_dim, n_samples=self.n_levels,
                           L_u=latent_dim, uz_kwargs=uz_kwargs)
                  if self.n_levels > 1 else None)
        self.learn_zu_prior_scale = learn_zu_prior_scale
        if self.uz is not None:
            init = torch.full((latent_dim,), float(zu_prior_scale))
            if learn_zu_prior_scale:
                self.pz_scale = nn.Parameter(init)
            else:
                self.register_buffer("pz_scale", init)
        else:
            self.pz_scale = None

        # Optional stochastic *latent* batch random effect.  Its p/q pairing is
        # not the historical z-u penalty: it is a real ELBO KL added by every
        # active likelihood family below.  Create it even for one batch when
        # explicitly requested; this makes the mode a valid per-sample latent
        # ablation on a single-study cohort while the batch input is constant.
        self.latent_batch_re = (
            _AmortizedBatchRandomEffect(
                latent_dim, hidden, self.n_levels,
                hidden=latent_batch_re_hidden,
                n_layers=latent_batch_re_layers,
                embed_dim=latent_batch_re_embed_dim,
                conditioner=latent_batch_re_conditioner,
                uz_type=uz_type, uz_kwargs=uz_kwargs,
                init_logvar=latent_batch_re_init_logvar)
            if latent_batch_re_mode == "amortized" else None)

        self.zero_inflated = zero_inflated
        # the LEARNED component exists for "per_sample" and for "gate" (which is
        # that gate plus the batch-wide table); the two data-derived modes have
        # no parameters at all.
        self.gate = (_ZeroInflationGate(
                        K, self.n_levels,
                        decoder_dim=(hidden if zi_gate_source == "decoder" else None))
                     if (zero_inflated and zi_mode in ("per_sample", "gate"))
                     else None)

        self.subj_re = (_GaussianRandomEffect(n_subjects, latent_dim)
                        if sample_mode == "mixed" and n_subjects > 0 else None)

        self.enc_mu     = nn.Linear(hidden, latent_dim)
        self.enc_logvar = nn.Linear(hidden, latent_dim)
        # ── posterior covariance shape (see ENC_COV_MODES) ────────────────────
        # enc_logvar always carries the DIAGONAL part, in both structured modes,
        # so u_min_logvar keeps meaning exactly what it meant and "diag" stays
        # bit-identical (enc_factor is None -> _reparam_q/_kl_u take the old
        # code path unchanged).  Both structured heads are ZERO-INITIALISED, so
        # training STARTS at the mean-field posterior and departs from it only
        # if the data pay for it: at L = 0 / strict = 0 the two modes reduce
        # exactly to "diag", and -- unlike HeteroLowRankCov's own L, whose KL is
        # degree >= 2 in L and therefore has a zero gradient at L = 0 -- the KL
        # here contains sum(L^2) and the RECONSTRUCTION term is degree 1 in L
        # through the reparameterized draw, so zero-init is a genuine warm start
        # and not a fixed point.
        if enc_cov not in ENC_COV_MODES:
            raise ValueError(f"enc_cov must be one of {ENC_COV_MODES}, got {enc_cov!r}")
        if enc_cov != "diag" and u_prior in DIRICHLET_U_PRIORS:
            # enc_cov shapes a GAUSSIAN posterior covariance; a Dirichlet q has
            # no such factor, so the request cannot be honoured at all.
            raise ValueError(
                f"enc_cov={enc_cov!r} is a Gaussian posterior covariance and "
                f"u_prior={u_prior!r} replaces q with a Dirichlet.")
        if enc_cov != "diag" and getattr(self, "u_prior", None) is not None:
            # The learned Gaussian/MoG prior scores a DRAW of u against the
            # prior and subtracts a mean-field entropy computed from logvar
            # alone (LearnedGaussianPrior.kl), which is no longer q's entropy
            # once the posterior carries an off-diagonal factor. Refuse rather
            # than report a KL that is silently wrong by a determinant.
            raise ValueError(
                f"enc_cov={enc_cov!r} is only implemented against the standard "
                "N(0, I) prior; u_prior's entropy term assumes a mean-field q.")
        self.enc_cov = enc_cov
        self.enc_cov_rank = int(enc_cov_rank)
        self.enc_factor = None
        if enc_cov == "lowrank":
            if self.enc_cov_rank < 1:
                raise ValueError("enc_cov='lowrank' needs enc_cov_rank >= 1 "
                                 "(rank 0 IS enc_cov='diag'; say that instead)")
            self.enc_factor = nn.Linear(hidden, latent_dim * self.enc_cov_rank)
            nn.init.zeros_(self.enc_factor.weight); nn.init.zeros_(self.enc_factor.bias)
        elif enc_cov == "full":
            n_strict = latent_dim * (latent_dim - 1) // 2
            self.enc_factor = nn.Linear(hidden, n_strict)
            nn.init.zeros_(self.enc_factor.weight); nn.init.zeros_(self.enc_factor.bias)
            self.register_buffer("_tril_idx",
                                 torch.tril_indices(latent_dim, latent_dim, offset=-1),
                                 persistent=False)
        # floor on q(u|x)'s logvar (default -inf = off, bit-identical to before
        # this knob existed). TreeRatioVAE/FlatVAE previously had no such guard.
        # Rare, weakly-
        # marginal signals (e.g. "this sample lacks taxon X") get folded into a
        # narrow, near-zero-variance slice of u under a beta-weighted KL that
        # has no reason to keep them wide; a fresh N(0,I) prior draw at
        # generation time then rarely lands back in that slice (measured:
        # logit(theta) shrinkage nearly triples going from reconstruction to
        # prior-sampled generation on a real sparse node). Flooring logvar
        # can't fix the encoder's MEAN placement, but it stops the optimizer
        # from finding "make q(u) degenerate" a free way to cut KL.
        self.u_min_logvar = float(u_min_logvar)
        self.sn_head = (nn.Linear(latent_dim, self.n_levels)
                        if sn_head_weight > 0 and self.n_levels > 1 else None)
        self.u_disc = (_BatchDiscriminator(latent_dim, self.n_levels,
                                           hidden=u_adv_hidden, n_layers=u_adv_n_layers)
                      if u_adv_weight > 0 and self.n_levels > 1 else None)

    # ── inference ─────────────────────────────────────────────────────────────
    def _feature(self, counts):
        raise NotImplementedError

    def _enc_hidden(self, counts, s=None):
        feat = self._feature(counts)
        if self.enc_cond == "none":
            return self.enc(feat)
        if s is None:                                       # reference level
            s = torch.zeros(counts.shape[0], dtype=torch.long, device=counts.device)
        return self.enc(feat, s)

    def encode(self, counts, s=None):
        """(mu, logvar) of q(u | x, s) -- the mean and the DIAGONAL part.

        Unchanged signature under every ``enc_cov``: the structured modes add a
        factor on top of this diagonal, they do not replace it, and every
        external caller (the dashboard, the eval scripts, vamp_prior) wants
        exactly these two.  ``_posterior`` is the internal three-value form the
        ELBO uses.
        """
        h = self._enc_hidden(counts, s)
        if self.u_dirichlet is not None:
            # A Dirichlet q has no mu/logvar heads; report its OWN moments so
            # every caller that wants a posterior summary gets the right one.
            return self.u_dirichlet.mean_and_logvar(self.u_dirichlet.concentration(h))
        return self.enc_mu(h), self.enc_logvar(h).clamp_min(self.u_min_logvar)

    def _posterior(self, h):
        """(mu, logvar, factor) from an encoder hidden state.

        ``factor`` is None under ``enc_cov="diag"`` (so every downstream helper
        takes its historical path), the (B, latent_dim, r) low-rank factor L
        under "lowrank", or the (B, latent_dim, latent_dim) strictly-lower block
        of the Cholesky factor under "full".
        """
        if self.u_dirichlet is not None:
            # alpha rides in the `factor` slot, which every family already
            # threads from here into _reparam_q and _u_prior_kl. That keeps the
            # simplex latent stateless -- no cached tensor between calls -- and
            # leaves all six elbo() bodies untouched.
            alpha = self.u_dirichlet.concentration(h)
            mean, logvar = self.u_dirichlet.mean_and_logvar(alpha)
            return mean, logvar, alpha
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h).clamp_min(self.u_min_logvar)
        if self.enc_factor is None:
            return mu, logvar, None
        raw = self.enc_factor(h)
        if self.enc_cov == "lowrank":
            return mu, logvar, raw.view(-1, self.latent_dim, self.enc_cov_rank)
        strict = mu.new_zeros(raw.shape[0], self.latent_dim, self.latent_dim)
        strict[:, self._tril_idx[0], self._tril_idx[1]] = raw
        return mu, logvar, strict

    def _posterior_mean(self, h):
        """The posterior mean of ``u`` from an encoder hidden state.

        Every point-reconstruction path goes through this rather than reading
        ``enc_mu`` directly, because under a Dirichlet latent the Gaussian mean
        head exists but is never trained: using it would decode an arbitrary
        vector and look like a merely bad reconstruction instead of a bug.
        """
        if self.u_dirichlet is not None:
            return self.u_dirichlet.mean_and_logvar(
                self.u_dirichlet.concentration(h))[0]
        return self.enc_mu(h)

    @staticmethod
    def reparam(mu, logvar):
        """The plain DIAGONAL reparameterised draw.

        Kept exactly as it was, and still the right thing for every caller that
        holds only (mu, logvar) -- vamp_prior, the latent plotting scripts.
        The ELBO instead goes through ``_reparam_q``, which honours ``enc_cov``.
        """
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def _reparam_q(self, mu, logvar, factor=None):
        """Reparameterised draw from q(u | x, s) under this model's ``enc_cov``.

        "diag"    mu + sigma * eps
        "lowrank" mu + sigma * eps_d + L eps_r          (Sigma = L L^T + diag(var))
        "full"    mu + C eps, C = strict + diag(sigma)  (Sigma = C C^T)

        Under a Dirichlet latent ``factor`` carries alpha and the draw is
        Dirichlet.rsample; a caller that passes no factor there would be asking
        for a Gaussian draw from a simplex posterior, so it raises instead of
        silently returning the wrong latent.
        """
        if self.u_dirichlet is not None:
            if factor is None:
                raise ValueError(
                    "u_prior is a Dirichlet latent: _reparam_q needs the alpha "
                    "returned by _posterior() in the `factor` argument.")
            return self.u_dirichlet.rsample(factor)
        u = self.reparam(mu, logvar)
        if factor is None or self.enc_cov == "diag":
            return u
        if self.enc_cov == "lowrank":
            eps_r = torch.randn(factor.shape[0], factor.shape[2], 1,
                                device=factor.device, dtype=factor.dtype)
            return u + (factor @ eps_r).squeeze(-1)
        # "full": the diagonal draw above already contributed diag(sigma) @ eps,
        # so only the strictly-lower block is left -- but it must multiply the
        # SAME eps, which reparam() consumed internally. Redo the draw here.
        eps = torch.randn_like(mu)
        C = factor + torch.diag_embed(torch.exp(0.5 * logvar))
        return mu + (C @ eps.unsqueeze(-1)).squeeze(-1)

    def _kl_u(self, mu, logvar, factor=None, free_bits: float = 0.0):
        """KL( q(u|x,s) || N(0, I) ) per sample, averaged over the batch.

        Under "diag" this is exactly ``kl_u_gaussian`` (including its free_bits
        floor).  The structured modes use
        ``KL = 0.5 * (tr(Sigma) + ||mu||^2 - n - logdet Sigma)``:
          lowrank  tr = sum(L^2) + sum(var),
                   logdet = logvar.sum() + logdet(I_r + L^T diag(var)^-1 L)
                   (matrix determinant lemma -- an r x r determinant, not n x n)
          full     tr = sum(C^2), logdet = 2*sum(log diag C) = logvar.sum()
        """
        if factor is None or self.enc_cov == "diag":
            return kl_u_gaussian(mu, logvar, free_bits)
        if free_bits:
            # free_bits floors each latent dimension's OWN KL contribution,
            # which only exists when the KL decomposes across dimensions -- it
            # does not once Sigma has off-diagonal structure. See CLAUDE.md's
            # free_bits section for what the floor is for (the conjugate DM
            # likelihoods collapsing u); pair it with enc_cov="diag".
            raise ValueError(
                f"free_bits={free_bits} is only defined for a factorised "
                f"posterior; enc_cov={self.enc_cov!r} has no per-dimension KL.")
        n = mu.shape[-1]
        var = logvar.exp()
        if self.enc_cov == "lowrank":
            trace = (factor ** 2).sum((-2, -1)) + var.sum(-1)
            A = factor / var.unsqueeze(-1)                     # diag(var)^-1 L
            r = factor.shape[-1]
            M = (torch.eye(r, device=factor.device, dtype=factor.dtype)
                 + factor.transpose(-2, -1) @ A)
            logdet = logvar.sum(-1) + torch.logdet(M)
        else:                                                  # "full"
            C = factor + torch.diag_embed(torch.exp(0.5 * logvar))
            trace = (C ** 2).sum((-2, -1))
            logdet = logvar.sum(-1)
        return (0.5 * (trace + mu.pow(2).sum(-1) - n - logdet)).mean()

    def _u_prior_kl(self, mu, logvar, u, factor=None, free_bits: float = 0.0):
        """KL( q(u|x,s) || p(u) ), routed through whichever u-prior is fitted.

        THE SINGLE ENTRY POINT for the u KL. Every family's ``elbo`` calls this
        rather than ``_kl_u`` directly, so a fitted prior takes effect uniformly
        instead of only where someone remembered to wire it. ``free_bits`` is
        passed through explicitly (rather than read off ``self``) because the
        families disagree about it: the tree/DM/PLN elbos pass ``self.free_bits``
        and FlatVAE/LTNCovVAE deliberately do not, and that difference predates
        this hook and is preserved exactly.
        """
        if getattr(self, "u_dirichlet", None) is not None:
            if factor is None:
                raise ValueError(
                    "u_prior is a Dirichlet latent: _u_prior_kl needs the alpha "
                    "returned by _posterior() in the `factor` argument.")
            if free_bits:
                # The constructor's own free_bits guard cannot catch this for
                # DM/DTM/PLN, which assign self.free_bits AFTER super().__init__
                # and so read 0.0 there. Here the value arrives from the caller,
                # so the refusal always fires -- at step 0, before any training.
                raise ValueError(
                    f"free_bits={free_bits} floors a per-dimension Gaussian KL; "
                    "a Dirichlet latent has no such decomposition. Set "
                    "free_bits=0 with u_prior='dirichlet'/'learned_dirichlet'.")
            return self.u_dirichlet.kl(factor)
        if getattr(self, "u_prior", None) is None:
            return self._kl_u(mu, logvar, factor, free_bits)
        return self.u_prior.kl(mu, logvar, u)

    @torch.no_grad()
    def sample_u_prior(self, n: int, device):
        """Draw the ``u`` prior -- the fitted one when there is one, else N(0,I).

        Previously the learned-prior branch lived on TreeRatioVAE only; it moved
        here with the prior itself so every family generates from the prior it
        was actually fitted against.
        """
        if getattr(self, "u_dirichlet", None) is not None:
            return self.u_dirichlet.sample(n, device)
        if getattr(self, "u_prior", None) is not None:
            return self.u_prior.sample(n)
        return torch.randn(n, self.latent_dim, device=device)

    def _apply_uz_base(self, u, s):
        """Deterministic historical u→z map, before optional stochastic RE."""
        if self.uz is None or s is None:
            return u
        z_base, eps = self.uz(u, s)
        return z_base + eps

    def _apply_latent_batch_re(self, z, u, s, h=None, posterior=False,
                               sample=False):
        """Add the p/q random effect and return ``(z, KL, E||r||²)``.

        ``posterior=True`` is only valid with encoder state ``h`` and is used in
        the ELBO/PPC/reconstruction.  The default prior branch is deliberately
        deterministic (its conditional mean): existing latent diagnostics can
        compare real z values reproducibly.  ``generate`` explicitly requests
        ``sample=True`` so prior samples carry p(r|u,b)'s uncertainty.
        """
        if self.latent_batch_re is None or s is None:
            zero = z.new_zeros(())
            return z, zero, zero
        # The data tensor keeps its original study labels even when a model is
        # explicitly unconditional.  That model has one learned level, so map
        # every label to its sole reference level before indexing the RE module.
        s_eff = s if self.n_levels > 1 else torch.zeros_like(s)
        p_mean, p_logvar = self.latent_batch_re.prior(u, s_eff)
        if posterior:
            q_mean, q_logvar = self.latent_batch_re.posterior(h, u, s_eff)
            r = self.latent_batch_re.sample(q_mean, q_logvar) if sample else q_mean
            return z + r, self.latent_batch_re.kl(q_mean, q_logvar, p_mean, p_logvar), \
                r.pow(2).sum(-1).mean()
        r = self.latent_batch_re.sample(p_mean, p_logvar) if sample else p_mean
        return z + r, z.new_zeros(()), r.pow(2).sum(-1).mean()

    def _apply_uz(self, u, s, *, h=None, posterior=False, sample=False):
        """u→z map plus optional matched stochastic batch random effect.

        Without the new mode this is bit-identical to the legacy method.  With
        it, default calls return the conditional prior mean; pass
        ``posterior=True`` for q(r|x,u,b) and ``sample=True`` for an actual draw.
        """
        z = self._apply_uz_base(u, s)
        return self._apply_latent_batch_re(z, u, s, h=h, posterior=posterior,
                                           sample=sample)[0]

    def _gate_logits(self, s=None, decoder_state=None):
        return (self.gate(s, decoder_state) if self.gate is not None else None)

    def _resolve_depth(self, *, counts=None, n=None, batch_id=None, z=None, s=None):
        """Depth for ``sample_counts()``: the legacy fixed int, or (when
        ``count_depth == "n_reads"``) real per-sample sequencing depth N_n.

        ``z``/``s`` are accepted and IGNORED here.  They exist because the
        Poisson-root family (pln.py) MODELS N as a function of z rather
        than taking it from the data, and overrides this method to do so; every
        other family's depth is data-derived and needs neither.

        Two cases, no third: ``counts`` is given for RECONSTRUCTION, where a
        real observed row exists — its own row total IS its real N_n exactly
        (that is how ``sample_counts`` built it in the first place), so no
        separate lookup is needed. ``batch_id``/``n`` are given for GENERATION,
        where no real row exists, so depth is a bootstrap draw from that
        batch's real N_n pool (empirical, per the project's chosen semantics:
        generated depth heterogeneity should match the real batch's, not one
        fixed reference value).

        ``poisson_depth=True`` inserts a third case AHEAD of both: N is then a
        modelled quantity, so generation draws it from the model
        (``N ~ Poisson(exp(phi_0(z)))``) and never consults the empirical pool
        or a fixed ``count_depth``.  Reconstruction still reuses the row's own
        observed N, since a reconstruction conditions on a real sample.
        """
        if self.total is not None:
            if counts is not None:
                return counts.sum(-1, keepdim=True)
            if z is not None:
                with torch.no_grad():
                    log_rate = self.total.log_rate(self.dec(z), sample=True)
                    rate = log_rate.exp().clamp(1.0, 1e12)
                    return torch.poisson(rate).clamp_min(1.0).unsqueeze(-1)
            # No z to condition on (a caller outside generate()): fall through
            # to the inherited data-derived behaviour rather than inventing one.
        if not (isinstance(self.count_depth, str)
                and self.count_depth in REAL_DEPTH_MODES):
            return self.count_depth
        if counts is not None:
            # RECONSTRUCTION conditions on a real observed row, whose N is
            # observed too -- so this branch is the same under every depth_gen.
            # depth_gen is a model of how a NEW sample's depth arises, and a
            # reconstruction is not a new sample.
            return counts.sum(-1, keepdim=True)
        if self.depth_gen in ("poisson", "poisson_global"):
            idx = int(batch_id) if self.depth_gen == "poisson" else 0
            rate = self.depth_log_lambda[idx].exp().detach()
            return torch.poisson(rate.expand(n)).clamp_min(1.0).unsqueeze(-1)
        return bootstrap_batch_depth(self.batch_depth_pool, self.batch_depth_pool_n,
                                     batch_id, n)

    # ── generation ────────────────────────────────────────────────────────────
    def _gated_props(self, z, s, apply_gate, **kw):
        raise NotImplementedError

    #: Tail-only temperature on the GENERATED composition (treevae.tail_temp).
    #: CLASS attributes, not constructor arguments, and deliberately so: this
    #: adds no parameters and no state-dict entry, it is not part of the fitted
    #: model, and every concrete subclass here restates its own __init__
    #: signature in full -- threading a kwarg through eight of them would imply
    #: a structural setting that this is not. ``set_tail_temperature`` is the
    #: supported way to change it, including on an already-loaded checkpoint.
    tail_temp = 1.0
    tail_cutoff = 1e-3

    def set_tail_temperature(self, temp=1.0, cutoff=1e-3):
        """Set the generation-time tail temperature, validating eagerly.

        Returns self so a caller can chain it onto a build/load expression.
        """
        temp = 1.0 if temp is None else float(temp)
        cutoff = float(cutoff)
        if not tail_temp_off(temp):
            # fail here, not at the first generate() halfway through a sweep
            tail_log_props(torch.zeros(1, 2).log_softmax(-1), temp, cutoff)
        self.tail_temp, self.tail_cutoff = temp, cutoff
        return self

    def _tail(self, props):
        """Apply this model's tail temperature to a decoded composition.

        Called at every GENERATION site (generate / reconstruct /
        reconstruct_predictive) and nowhere else -- elbo() does not route
        through _gated_props, so the likelihood, and therefore training, is
        untouched by this setting. At the default tail_temp=1.0 this returns
        ``props`` unchanged by identity, not approximately.
        """
        if tail_temp_off(getattr(self, "tail_temp", 1.0)):
            return props
        return tail_props(props, self.tail_temp, self.tail_cutoff)

    @torch.no_grad()
    def generate(self, batch_id, n, mode="prior", vamp_counts=None, vamp_s=None,
                 return_counts=False, depth=None, apply_gate=True, cov_free=False,
                 **kw):
        """Generate ``n`` samples conditioned on the covariate level ``batch_id``
        (the study/batch index).

        mode="prior" draws u ~ N(0, I); mode="vamp" encodes real reference samples
        (``vamp_counts``/``vamp_s``) and decodes them under the TARGET level, the
        counterfactual "what would this sample look like in study b" transfer.
        ``cov_free=True`` skips the u→z residual, giving the batch-free
        composition.
        """
        device = self.enc_mu.weight.device
        s_tgt = torch.full((n,), int(batch_id), dtype=torch.long, device=device)
        if mode == "vamp":
            assert vamp_counts is not None, "mode='vamp' needs vamp_counts"
            idx = torch.randint(0, vamp_counts.shape[0], (n,), device=device)
            s_enc = vamp_s[idx].to(device) if vamp_s is not None else None
            mu, logvar = self.encode(vamp_counts[idx].to(device), s_enc)
            u = self.reparam(mu, logvar)
        elif mode == "prior":
            u = self.sample_u_prior(n, device)
        else:
            raise ValueError(f"unknown mode {mode!r}")

        z = u if cov_free else self._apply_uz(u, s_tgt, sample=True)
        z = gen_subject_re(self, z, n, device)
        props = self._gated_props(z, s_tgt, apply_gate, **kw)
        props = self._tail(props)
        if return_counts:
            # z/s_tgt are threaded through so a family that MODELS the depth
            # (pln.py) can draw N from the same z the composition came from,
            # instead of from the batch's empirical pool. Ignored by everyone
            # else -- see _resolve_depth.
            d = (depth if depth is not None
                 else self._resolve_depth(n=n, batch_id=batch_id, z=z, s=s_tgt))
            return props, emit_counts(self, props, d)
        return props

    @torch.no_grad()
    def encode_u(self, counts, s=None):
        """Posterior-mean latent u — the BATCH-CORRECTED representation."""
        return self.encode(counts, s)[0]

    @torch.no_grad()
    def reconstruct(self, counts, s=None, cov_free=True, apply_gate=True,
                    return_counts=False, depth=None, **kw):
        """Reconstruct each sample from its posterior-mean u.

        ``cov_free=True`` (default) skips the u→z residual and so returns the
        BATCH-CORRECTED composition — exact here, because the decoder never sees
        the covariate.  ``cov_free=False`` keeps the sample's own batch effect.
        """
        h = self._enc_hidden(counts, s)
        u = self._posterior_mean(h)
        z = u if cov_free else self._apply_uz(u, s, h=h, posterior=True)
        props = self._gated_props(z, s, apply_gate, **kw)
        props = self._tail(props)
        if return_counts:
            d = depth if depth is not None else self._resolve_depth(counts=counts)
            return props, emit_counts(self, props, d)
        return props

    @torch.no_grad()
    def reconstruct_predictive(self, counts, s=None, n_rep=100, cov_free=False,
                               apply_gate=True, depth=None, **kw):
        """Posterior-predictive replicates for a Bayesian PPC: draw ``n_rep``
        fresh reparameterised u ~ q(u|x,s) per sample and decode each one
        (gate + count sampling included), giving ``n_rep`` independently
        simulated datasets built from the model's own approximate posterior
        rather than a single point estimate. Backs the dashboard's
        zero-structure check (observed vs simulated proportion of zeros per
        taxon/per sample).

        Returns counts of shape ``(n_rep, N, K)``. ``cov_free=False``
        (default) keeps each sample's own batch effect, matching
        :meth:`reconstruct`.
        """
        h = self._enc_hidden(counts, s)
        n = counts.shape[0]
        s_r = s.repeat(n_rep) if s is not None else None
        if self.u_dirichlet is not None:
            # Posterior predictive under the simplex latent: n_rep Dirichlet
            # draws per row. Going through reparam() here would draw a Gaussian
            # around the untrained mean head, which is the one place this would
            # have shown up as a quietly poor score rather than an error.
            alpha = self.u_dirichlet.concentration(h).repeat(n_rep, 1)
            u = self.u_dirichlet.rsample(alpha)
        else:
            mu = self.enc_mu(h)
            logvar = self.enc_logvar(h).clamp_min(self.u_min_logvar)
            u = self.reparam(mu.repeat(n_rep, 1), logvar.repeat(n_rep, 1))
        h_r = h.repeat(n_rep, 1)
        z = u if cov_free else self._apply_uz(u, s_r, h=h_r, posterior=True,
                                               sample=True)
        # LN/LTN's output residual is a genuine latent with an amortized
        # posterior q(eps|x). A posterior-predictive replicate must draw it from
        # that posterior; leaving eps=None asks _gated_props() to draw from the
        # PRIOR, which is correct for generate() but not for reconstruction.
        # Dedicated ltn_cov/ln_cov classes expose the same interface under
        # ``psi_cov``; conjugate models have no such residual and keep their own
        # Beta/Dirichlet decoder draw unchanged.
        output_residual = None
        for attr in ("psi_residual", "logit_residual", "psi_cov", "phi_residual"):
            candidate = getattr(self, attr, None)
            if candidate is not None and hasattr(candidate, "posterior"):
                output_residual = candidate
                break
        if output_residual is None:
            props = self._gated_props(z, s_r, apply_gate, **kw)
            props = self._tail(props)
        else:
            eps_mu, eps_logvar = output_residual.posterior(h_r)
            eps = output_residual.sample(eps_mu, eps_logvar)
            props = self._gated_props(z, s_r, apply_gate, eps=eps, **kw)
            props = self._tail(props)
        if depth is not None:
            d = depth
        else:
            d = self._resolve_depth(counts=counts)
            if torch.is_tensor(d):
                d = d.repeat(n_rep, 1)     # (n,1) real depths -> (n_rep*n, 1)
        rep_counts = emit_counts(self, props, d)
        return rep_counts.view(n_rep, n, -1)


def _warn_inert_eps(kind: str, dist: str, eps_to_mlp: bool, explicit: bool):
    """The residual latent is DRAWN and charged a KL, but its realized value
    never reaches the decoder, under exactly one combination.

    ``"gaussian"``/``"dirichlet"`` route eps into the head only through
    ``psi_eps_to_mlp``/``logit_eps_to_mlp``; with that off, ``_psi_cond`` /
    ``_logit_cond`` return the z-only hidden state and eps is discarded. The
    model still trains (the output head supplies its own noise), but it pays KL
    for a latent it does not use, and -- the reason this warns rather than
    stays silent -- the covariance that shapes eps's prior (``psi_cov`` /
    ``logit_cov``: diag, lowrank, full, glasso, every glasso_lambda) then has
    NO effect on the generated distribution. A covariance sweep run in this
    configuration measures nothing. Measured on a silent config before the
    2026-09-05 default revert: max|props(eps=0) - props(eps=5)| == 0.0 exactly.

    Not an error, because checkpoints trained between 2026-09-02 and
    2026-09-05 are in exactly this state and must stay loadable.
    """
    if explicit and dist in ("gaussian", "dirichlet") and not eps_to_mlp:
        warnings.warn(
            f"{kind}_dist={dist!r} with {kind}_eps_to_mlp=False: the residual "
            f"eps is drawn and charged a KL but never reaches the decoder, so "
            f"{kind}_cov has no effect on what is generated. Use "
            f"{kind}_dist='legacy' for the additive logistic-normal, or set "
            f"{kind}_eps_to_mlp=True.", RuntimeWarning, stacklevel=3)


class TreeRatioVAE(_CovVAEBase):
    """Logistic-Tree-Normal VAE: Gaussian latent → per-node log-odds psi →
    product of Binomial splits down the binary tree (Wang, Mao & Ma,
    arXiv 2106.15051), plus an optional zero-inflation gate."""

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
        unconditional: bool = False,
        uz_type:     str = "xattn1",
        enc_cond:    str = "cov",
        loss_mode:   str = "elbo",
        kl_z_weight: float = 1.0,
        zu_prior_scale: float = 0.0,
        learn_zu_prior_scale: bool = False,
        sn_head_weight: float = 0.0,
        u_adv_weight: float = 0.0,
        u_adv_hidden: int = 64,
        u_adv_n_layers: int = 1,
        u_adv_grl_lambda: float = 1.0,
        sample_mode: str = "iid",
        n_subjects:  int = 0,
        zero_inflated: bool = True,
        zi_mode: str = "per_sample",
        # ``batch``/``legacy_presence`` exactly reproduce the historical gate.
        # ``decoder``/``masked_multinomial`` is the coherent, sample-specific
        # structural-zero model used by the Vatanen repair.
        zi_gate_source: str = "batch",
        zi_objective: str = "legacy_presence",
        zi_max_states: int = 65_536,
        batch_taxon_present: torch.Tensor = None,
        batch_taxon_prev: torch.Tensor = None,
        batch_depth_pool: torch.Tensor = None,
        batch_depth_pool_n: torch.Tensor = None,
        # The generative model of the sequencing depth N (DEPTH_GEN_MODES):
        # "empirical" (default) bootstraps N from the target batch's real
        # depths; "poisson" fits N ~ Poisson(lambda_b) with lambda estimated.
        depth_gen: str = "empirical",
        # "LTN WITH A POISSON START": add a log-normal Poisson head for the
        # total, phi_0|z ~ N(mu_0(z), sigma_0^2), N|phi_0 ~ Poisson(exp(phi_0)),
        # leaving the tree-ratio composition exactly as it is.  This is the
        # one-factor "is N modelled or conditioned on?" ablation of LTN, and it
        # is what the ``pln_tree`` ALIAS used to mean before 2026-09-08; the
        # published PLN-Tree (a latent Markov chain down the tree levels) is
        # ``pln_tree`` now and lives in pln.py.  Off by default.
        poisson_depth: bool = False,
        init_log_rate: float = 0.0,
        # Covariance shape of q(u | x, s) -- see ENC_COV_MODES. "diag" is the
        # mean-field posterior every existing checkpoint was trained with and is
        # bit-identical; "lowrank"/"full" let the encoder express correlated
        # posterior uncertainty across latent dimensions.
        enc_cov: str = "diag",
        enc_cov_rank: int = 4,
        uz_kwargs: dict = None,
        # Optional conditional stochastic r added after the deterministic u→z
        # map.  Defaults preserve every existing checkpoint and experiment.
        latent_batch_re_mode: str = "none",
        latent_batch_re_hidden: int = 64,
        latent_batch_re_layers: int = 1,
        latent_batch_re_embed_dim: int = 16,
        latent_batch_re_conditioner: str = "mlp",
        latent_batch_re_init_logvar: float = -4.0,
        # THE DECODER IS STOCHASTIC GIVEN z.  psi = mu_psi(z) + eps,
        # eps ~ N(0, Sigma): z parameterises a DISTRIBUTION over the node
        # log-odds, it is not a point estimate of them.  That is the same
        # contract TreeDMVAE honours with theta ~ Beta(a(z), b(z)), and it is
        # what keeps an LTN-vs-DTM comparison a comparison of two LIKELIHOODS
        # rather than of a stochastic decoder against a deterministic one.
        # The batch effect stays deterministic and upstream of this: it is
        # added to the u draw by the u->z residual, and z then enters here as a
        # parameter.  Default flipped to True on 2026-08-31 -- it used to be
        # False, so any model built OUTSIDE loader.build_vae (tests, the
        # dashboard, one-off diagnostic scripts) silently got a point decoder
        # whose only per-sample variability came through the latent.  Setting
        # it False is still allowed, but it is now a deliberate ablation
        # (the zoo/unified VAE row) rather than what you get by saying nothing.
        psi_explicit_effects: bool = True,
        psi_noise_rank: int = 8,
        # COVARIANCE PARAMETERIZATION of the psi residual -- "lowrank" (the
        # original L L^T + diag(d)), "diag" (independent splits) or "glasso"
        # (full precision + Wang 2012's L1 shrinkage). See make_psi_residual.
        psi_cov: str = "lowrank",
        glasso_lambda: float = 10.0,
        # Sigma as a FUNCTION OF z, decoded per sample, instead of a global
        # nn.Parameter. See HeteroLowRankCov -- this is what makes LTN's noise
        # model heteroscedastic like DM/DTM's already is.
        psi_hetero: bool = False,
        # The additive per-node covariate embedding. Separable from the
        # residual because the covariance experiments want the residual WITHOUT
        # it -- batch should reach psi only through the u->z residual there, so
        # the two arms differ in the covariance alone.
        # DEFAULT False (flipped with psi_explicit_effects on 2026-08-31): now
        # that the residual is on by default, letting the embedding ride along
        # with it would put the covariate back inside the decoder and break the
        # covariate-free contract -- the thing that makes decoding u an EXACT
        # batch-free view. loader.build_vae keeps the historical True for the
        # configs that name psi_explicit_effects themselves, so those stay
        # bit-identical.
        psi_cov_effect: bool = False,
        psi_iso_weight: float = 0.0,   # flatten L's spectrum; see
                                       # _PsiResidual.isotropy_penalty

        # ── psi_dist: what psi actually IS, downstream of dec_psi(cond) ──────
        # ``eps`` above (psi_residual) is a genuine variational latent -- its
        # own posterior/prior/KL are UNCHANGED by this axis in every mode.
        # psi_dist controls what happens to eps's REALIZED VALUE next:
        #   "legacy"    (default) -- today's behaviour, bit-identical, zero
        #                new parameters: psi = dec_psi(h_dec)
        #                [+ psi_cov_effect(s)] [+ eps]. Every existing
        #                config/checkpoint is silent about this key and gets
        #                exactly this arm, so nothing already trained moves.
        #   "gaussian"  -- psi is a FRESH, two-stage draw:
        #                mean = dec_psi(cond), psi ~ N(mean, Sigma_out(cond))
        #                via ``_ConditionalOutputCov``, ``cond`` = h_dec
        #                (``psi_eps_to_mlp=False``) or [h_dec, eps]
        #                (``psi_eps_to_mlp=True``). Because the sample uses
        #                FRESH reparameterization noise every call (training
        #                included), psi -- and therefore the generated
        #                proportions -- stays random even conditional on a
        #                fixed (z, eps), unlike "legacy"'s plain addition.
        #   "dirichlet" -- reuses TreeDMVAE's own per-node Beta-Binomial
        #                machinery (dec_ab + betabinom_tree_loglik, tree.py)
        #                as this class's output layer: a per-node
        #                theta ~ Beta(a,b) draw supplies the dispersion,
        #                closed-form (no sampling) at TRAINING time exactly
        #                like TreeDMVAE.elbo, sampled only in _gated_props at
        #                generation time. Unlike plain TreeDMVAE (which
        #                forces psi_explicit_effects off entirely), this mode
        #                can ALSO keep the eps latent and, via
        #                psi_eps_to_mlp, let it condition (a, b) -- a hybrid
        #                DTM does not have.
        psi_dist: str = "legacy",
        # Whether the realized eps additionally feeds INTO the head that
        # computes psi_dist's parameters (dec_psi under "gaussian", dec_ab
        # under "dirichlet"), concatenated onto h_dec. Requires
        # psi_explicit_effects=True (there must be an eps to feed) and is
        # rejected under psi_dist="legacy" (eps is already used there, purely
        # additively -- there is no separate head to route it into).
        psi_eps_to_mlp: bool = False,

        node_branch_length: torch.Tensor = None,
        branch_length_prior: bool = False,
        branch_length_power: float = 1.0,
        # per-dimension KL floor on kl_u, the same free_bits mechanism
        # TreeDMVAE uses (model.py's kl_u_gaussian docstring calls free_bits=0
        # the LTN/LN default)
        # -- default 0.0 is a no-op, bit-identical to before this existed.
        free_bits: float = 0.0,
        u_min_logvar: float = float("-inf"),
        # Optional MrVI-style estimated prior on the batch-corrected u latent.
        # "learned_gaussian" is one diagonal Gaussian; "learned_mog" learns a
        # diagonal mixture. "standard" retains the legacy N(0,I) exactly.
        u_prior: str = "standard",
        u_prior_components: int = 8,
        u_prior_min_logvar: float = -8.0,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.free_bits = float(free_bits)
        # The u prior is built by _init_common now (it is shared scaffold, not an
        # LTN-only ablation); these three kwargs are forwarded to it below.
        self._init_common(
            u_prior=u_prior, u_prior_components=u_prior_components,
            u_prior_min_logvar=u_prior_min_logvar,
            K=K, n_batches=n_batches, latent_dim=latent_dim, hidden=hidden,
            n_layers=n_layers, count_depth=count_depth, feature_dim=n_nodes,
            unconditional=unconditional, uz_type=uz_type, enc_cond=enc_cond,
            loss_mode=loss_mode, kl_z_weight=kl_z_weight,
            zu_prior_scale=zu_prior_scale,
            learn_zu_prior_scale=learn_zu_prior_scale,
            sn_head_weight=sn_head_weight,
            u_adv_weight=u_adv_weight, u_adv_hidden=u_adv_hidden,
            u_adv_n_layers=u_adv_n_layers, u_adv_grl_lambda=u_adv_grl_lambda,
            sample_mode=sample_mode,
            n_subjects=n_subjects, zero_inflated=zero_inflated, zi_mode=zi_mode,
            zi_gate_source=zi_gate_source, zi_objective=zi_objective,
            zi_max_states=zi_max_states,
            batch_taxon_present=batch_taxon_present,
            batch_taxon_prev=batch_taxon_prev,
            batch_depth_pool=batch_depth_pool,
            batch_depth_pool_n=batch_depth_pool_n,
            depth_gen=depth_gen,
            poisson_depth=poisson_depth, init_log_rate=init_log_rate,
            enc_cov=enc_cov, enc_cov_rank=enc_cov_rank,
            uz_kwargs=uz_kwargs,
            u_min_logvar=u_min_logvar,
            latent_batch_re_mode=latent_batch_re_mode,
            latent_batch_re_hidden=latent_batch_re_hidden,
            latent_batch_re_layers=latent_batch_re_layers,
            latent_batch_re_embed_dim=latent_batch_re_embed_dim,
            latent_batch_re_conditioner=latent_batch_re_conditioner,
            latent_batch_re_init_logvar=latent_batch_re_init_logvar)

        self.register_buffer("left_mask",   left_mask.float())
        self.register_buffer("parent_mask", parent_mask.float())
        self.register_buffer(
            "node_branch_length",
            (node_branch_length if node_branch_length is not None
             else torch.ones(n_nodes)).float(), persistent=False)

        self.dec_psi = nn.Linear(hidden, n_nodes)

        # explicit psi-space structure (LTN paper): a second stochastic residual
        # with a correlated low-rank+diagonal prior, plus an additive per-node
        # covariate effect, alongside (not replacing) the neural decoder.
        self.psi_explicit_effects = psi_explicit_effects
        self.psi_iso_weight = psi_iso_weight
        self.branch_length_prior  = branch_length_prior
        self.branch_length_power  = branch_length_power
        self.psi_cov_mode = psi_cov
        self.psi_hetero = bool(psi_hetero)
        if psi_explicit_effects and self.psi_hetero:
            if branch_length_prior:
                raise ValueError("branch_length_prior is a homoscedastic-only knob; "
                                 "psi_hetero decodes d(z) per sample instead.")
            if psi_iso_weight:
                # isotropy_penalty() shapes the spectrum of ONE global L; under
                # psi_hetero L is decoded per sample and the module does not
                # define it. Raise here rather than let elbo() die on an
                # AttributeError at the first training step.
                raise ValueError("psi_iso_weight is a homoscedastic-only knob "
                                 "(it shapes the spectrum of a single global L); "
                                 "psi_hetero decodes L(z) per sample.")
            # The covariance FORM must survive amortization, otherwise every
            # psi_cov level collapses to the same module. The low-rank factor's
            # rank IS the capacity axis:
            #   diag    -> rank 0        Sigma(z) = diag(d(z)),      K outputs
            #   lowrank -> rank r        + L(z) L(z)^T,              K(r+1)
            #   full    -> rank n_nodes  full-rank L L^T = full Sigma, K(K+1)
            # glasso is NOT offered heteroscedastic: its L1 acts on the PRECISION,
            # which would need a per-sample inverse of Sigma(z) every step. It is
            # also the wrong pairing conceptually -- glasso exists for the
            # small-n cohorts (jiez K/n=0.44, yachida 0.25) where there is not
            # enough data to amortize a per-sample covariance in the first place.
            if psi_cov == "glasso":
                raise ValueError(
                    "psi_cov='glasso' has no heteroscedastic form (its L1 is on "
                    "the precision). Use psi_hetero=False for the glasso arm, or "
                    "psi_cov='full' for an unpenalised per-sample covariance.")
            hetero_rank = {"diag": 0, "lowrank": psi_noise_rank,
                           "full": n_nodes}.get(psi_cov)
            if hetero_rank is None:
                raise ValueError(f"psi_hetero: psi_cov must be diag|lowrank|full, "
                                 f"got {psi_cov!r}")
            self.psi_residual = HeteroLowRankCov(
                n_nodes, hidden, dec_hidden=hidden, rank=hetero_rank)
            self.psi_cov_effect = (nn.Embedding(self.n_levels, n_nodes)
                                   if (psi_cov_effect and self.n_levels > 1)
                                   else None)
            if self.psi_cov_effect is not None:
                nn.init.zeros_(self.psi_cov_effect.weight)
        elif psi_explicit_effects:
            self.psi_residual = make_psi_residual(
                psi_cov, n_nodes, hidden, rank=psi_noise_rank,
                glasso_lambda=glasso_lambda,
                branch_length=(node_branch_length if branch_length_prior else None),
                branch_length_power=branch_length_power)
            self.psi_cov_effect = (nn.Embedding(self.n_levels, n_nodes)
                                   if (psi_cov_effect and self.n_levels > 1)
                                   else None)
            if self.psi_cov_effect is not None:
                nn.init.zeros_(self.psi_cov_effect.weight)
        else:
            self.psi_residual   = None
            self.psi_cov_effect = None

        # ── psi_dist dispatch: replace dec_psi's output distribution ────────
        # See the constructor docstring block above for what each value means.
        # This runs LAST, after psi_residual/psi_cov_effect exist, so it can
        # validate against them and, for "gaussian"/"dirichlet", swap out the
        # dec_psi head just constructed above -- mirroring EXACTLY how
        # TreeDMVAE.__init__ replaces the parent's dec_psi with its own dec_ab
        # (``hidden = self.dec_psi.in_features; del self.dec_psi; self.dec_ab
        # = nn.Linear(hidden, 2*n_nodes)``), just gated by a constructor flag
        # here instead of by subclassing.
        if psi_dist not in ("legacy", "gaussian", "dirichlet"):
            raise ValueError(
                f"psi_dist must be 'legacy'|'gaussian'|'dirichlet', got {psi_dist!r}")
        self.psi_dist = psi_dist
        self.psi_eps_to_mlp = bool(psi_eps_to_mlp)
        _warn_inert_eps("psi", psi_dist, self.psi_eps_to_mlp, psi_explicit_effects)
        if self.psi_eps_to_mlp and psi_dist == "legacy":
            raise ValueError(
                "psi_eps_to_mlp has no effect under psi_dist='legacy': eps is "
                "already added directly to psi there (psi = mu_psi(z) + eps), "
                "and 'legacy' has no separate mean/covariance head to route it "
                "into. Set psi_dist='gaussian' or 'dirichlet', or leave "
                "psi_eps_to_mlp at its default (False).")
        if self.psi_eps_to_mlp and not psi_explicit_effects:
            raise ValueError(
                "psi_eps_to_mlp needs an eps latent to feed into the head "
                "(psi_explicit_effects=True) -- there is no eps to route "
                "anywhere when psi_explicit_effects=False.")
        if psi_dist != "legacy" and self.psi_cov_effect is not None:
            # psi_cov_effect is the additive per-node batch embedding
            # (see its own constructor comment above). Under "gaussian" it
            # would double up with the new output head's own mean/cond
            # machinery for no clear benefit; under "dirichlet" there is no
            # sound way to add a per-node embedding to a softplus-positive
            # Beta concentration parameter (it could easily push a,b
            # negative-then-clamped in a way that has no clean
            # interpretation). Both are default-off (psi_cov_effect=False),
            # so this only ever fires for a config that deliberately turns
            # BOTH knobs on together.
            raise ValueError(
                f"psi_cov_effect=True is not supported together with "
                f"psi_dist={psi_dist!r}; leave psi_cov_effect at its default "
                "(False).")

        # cond_dim is the input width of whichever head produces psi_dist's
        # parameters: h_dec alone, or h_dec concatenated with the realized
        # eps when psi_eps_to_mlp widens it. h_dec itself (=self.dec(z)) is
        # ALWAYS z-only -- see _psi_cond's docstring for why that separation
        # matters (it is what keeps eps's OWN prior, under psi_hetero,
        # non-circular).
        cond_dim = hidden + (n_nodes if self.psi_eps_to_mlp else 0)
        self.psi_out_cov = None
        if psi_dist == "gaussian":
            # dec_psi now emits the MEAN of the two-stage draw, not psi
            # itself -- decode()/_psi_params() below never add eps to it
            # directly; _ConditionalOutputCov.sample() draws the actual psi.
            del self.dec_psi
            self.dec_psi = nn.Linear(cond_dim, n_nodes)
            self.psi_out_cov = _ConditionalOutputCov(
                n_nodes, cond_dim, rank=psi_noise_rank)
        elif psi_dist == "dirichlet":
            # Mirrors TreeDMVAE's own dec_ab exactly (same softplus + _EPS
            # positivity floor, same optional branch_scale division) -- see
            # decode()'s "dirichlet" branch below, which reuses
            # betabinom_tree_loglik (tree.py, the same function TreeDMVAE
            # uses) for the closed-form training likelihood.
            del self.dec_psi
            self.dec_ab = nn.Linear(cond_dim, 2 * n_nodes)
            if self.branch_length_prior:
                self.register_buffer(
                    "branch_scale",
                    branch_scale_from(self.node_branch_length,
                                      power=self.branch_length_power),
                    persistent=False)
            else:
                self.branch_scale = None

    def _psi_cond(self, h_dec, eps):
        """The conditioning vector fed to dec_psi ("gaussian")/dec_ab
        ("dirichlet")/psi_out_cov: ``h_dec`` alone, or ``[h_dec, eps]`` when
        ``psi_eps_to_mlp`` is on and ``eps`` is available.

        ``h_dec`` must always be ``self.dec(z)`` computed with z ALONE --
        never already widened with eps -- because under ``psi_hetero`` that
        SAME ``h_dec`` is also what eps's own prior Sigma(z) is conditioned
        on (``self.psi_residual.kl(..., cond=h_dec)`` /
        ``.sample_prior(..., cond=h_dec)``). If eps could feed back into the
        h_dec used for ITS OWN prior, that prior would depend on its own
        realization -- a circular, ill-defined distribution. Keeping this
        concatenation as a separate, later step (rather than baking it into
        ``self.dec`` itself) is what avoids that: eps is always drawn/scored
        against the z-only h_dec first, and only afterwards, here, does it
        optionally widen the input to the DOWNSTREAM heads that don't feed
        back into eps's own distribution.
        """
        if self.psi_eps_to_mlp and eps is not None:
            return torch.cat([h_dec, eps], dim=-1)
        return h_dec

    def _psi_params(self, h_dec, s, eps):
        """(params, gate_logits) from an already-computed ``h_dec`` (=
        ``self.dec(z)``), for whichever psi_dist this model was built with.
        ``params`` is ``psi`` under `"legacy"`/`"gaussian"` (the MEAN, for
        `"gaussian"` -- not yet sampled) or ``(a, b)`` under `"dirichlet"`.

        Factored out of decode() so elbo()/_gated_props() can call it a
        SECOND time -- once eps is known -- without recomputing the shared
        decoder trunk ``self.dec(z)`` (the expensive part; this is one
        Linear layer). That second call is only needed at all when
        ``psi_eps_to_mlp=True``, since only then does eps change what this
        function returns.
        """
        cond = self._psi_cond(h_dec, eps if self.psi_dist != "legacy" else None)
        gl = self._gate_logits(s, h_dec)
        if self.psi_dist == "dirichlet":
            ab = F.softplus(self.dec_ab(cond)) + _PSI_DIST_EPS
            a, bb = ab[..., :self.n_nodes], ab[..., self.n_nodes:]
            if self.branch_scale is not None:
                a, bb = a / self.branch_scale, bb / self.branch_scale
            return (a, bb), gl
        psi = self.dec_psi(cond)
        if self.psi_cov_effect is not None and s is not None:
            psi = psi + self.psi_cov_effect(s)
        return psi, gl

    def _feature(self, counts):
        return empirical_psi(counts, self.left_mask, self.parent_mask)

    def decode(self, z, s=None, eps=None, return_hidden=False):
        """Returns (psi, gate_logits) under psi_dist="legacy"/"gaussian", or
        (a, b, gate_logits) under psi_dist="dirichlet" -- with h_dec appended
        as the LAST element of the tuple when ``return_hidden``.  The output
        head is COVARIATE-FREE; s reaches the composition only through z (the
        u→z residual), the optional additive per-node covariate effect
        ("legacy" only), and the gate.

        Under "legacy" this returns the FULLY REALIZED psi (mu_psi(z) [+
        psi_cov_effect(s)] [+ eps], today's exact behaviour). Under
        "gaussian" it returns only the MEAN of the two-stage draw -- eps
        never gets added here even if passed, it only (optionally, via
        psi_eps_to_mlp) widens the head's input -- the caller (elbo()/
        _gated_props()) is responsible for calling
        ``self.psi_out_cov.sample(cond, mean)`` to get the actual psi. Under
        "dirichlet" this returns the decoded Beta concentrations (a, b)
        directly, mirroring TreeDMVAE.decode.

        ``h_dec`` is the shared decoder trunk output, z-only (see
        ``_psi_cond``'s docstring for why this must never itself be widened
        with eps). psi_hetero needs it because Sigma(z) is decoded from the
        same hidden state; returning it beats recomputing self.dec(z), which
        is the whole trunk."""
        h_dec = self.dec(z)
        if self.psi_dist == "dirichlet":
            (a, bb), gl = self._psi_params(h_dec, s, eps)
            return (a, bb, gl, h_dec) if return_hidden else (a, bb, gl)
        psi, gl = self._psi_params(h_dec, s, eps)
        if self.psi_dist == "legacy" and eps is not None:
            psi = psi + eps
        return (psi, gl, h_dec) if return_hidden else (psi, gl)

    def elbo(self, counts, s=None, beta: float = 1.0, n_train: int = None, subj=None):
        h = self._enc_hidden(counts, s)
        mu, logvar, u_factor = self._posterior(h)
        u, recon_w = moe_shared_u(self, mu, logvar, subj, factor=u_factor)
        z, kl_z, zu_penalty, eps_vec = uz_z_and_penalty(self.uz, self.pz_scale, u, s)
        z, kl_batch_re, batch_re_sqnorm = self._apply_latent_batch_re(
            z, u, s, h=h, posterior=True, sample=True)
        z, kl_subj_raw = add_subject_re(self, z, subj)

        # eps keeps its EXACT existing role regardless of psi_dist: an
        # amortized posterior sample q(eps|x) off the ENCODER hidden state h
        # (not h_dec -- see _psi_cond's docstring), with its own KL term
        # below. What changes downstream, by psi_dist, is only what eps gets
        # USED for once it is realized.
        if self.psi_residual is not None:
            eps_mu, eps_logvar = self.psi_residual.posterior(h)
            eps    = self.psi_residual.sample(eps_mu, eps_logvar)
        else:
            eps = None

        h_dec = self.dec(z)
        if self.psi_dist == "dirichlet":
            (a, bb), gate_logits = self._psi_params(h_dec, s, eps)
            # Closed-form Beta-Binomial marginal -- NO sampling at training
            # time, exactly like TreeDMVAE.elbo (betabinom_tree_loglik
            # already integrates theta ~ Beta(a,b) out analytically).
            log_lik     = betabinom_tree_loglik(counts, a, bb, self.left_mask, self.parent_mask)
            recon_abund = w_mean(-log_lik, recon_w)
            # zero-inflation mixture uses the Beta's MEAN split fraction as
            # the deterministic proportion input -- no new sampling noise,
            # mirroring TreeDMVAE.elbo exactly.
            theta_mean = a / (a + bb)
            psi_for_zi = torch.logit(theta_mean.clamp(1e-6, 1 - 1e-6))
            props      = tree_ratio_to_proportions(psi_for_zi, self.left_mask, self.parent_mask)
        else:
            if self.psi_dist == "gaussian":
                mean, gate_logits = self._psi_params(h_dec, s, eps)
                # THE fresh, two-stage draw -- see _ConditionalOutputCov's
                # docstring. cond must match what _psi_params used
                # internally to produce ``mean``, which is exactly what
                # _psi_cond(h_dec, eps) recomputes (cheap -- one Linear
                # layer's worth of work, not a re-run of self.dec(z)).
                cond = self._psi_cond(h_dec, eps)
                psi  = self.psi_out_cov.sample(cond, mean)
            else:  # "legacy"
                psi, gate_logits = self._psi_params(h_dec, s, eps)
                if eps is not None:
                    psi = psi + eps
            props   = tree_ratio_to_proportions(psi, self.left_mask, self.parent_mask)
            # zero_pseudocount (config, set by loader.build_vae; 0 = off and
            # bit-identical): the LIKELIHOOD target gives every absent taxon c
            # reads, so no split is unobserved or one-sided. The encoder input
            # and every evaluation still see the real zeros.
            pc = getattr(self, "zero_pseudocount", 0.0)
            target = counts if not pc else counts + pc * (counts == 0).to(counts.dtype)
            log_lik = ltn_log_likelihood(target, psi, self.left_mask, self.parent_mask)
            recon_abund = w_mean(-log_lik, recon_w)

        if self.psi_residual is not None:
            kl_eps = self.psi_residual.kl(eps_mu, eps_logvar, cond=h_dec)
            if self.psi_iso_weight:
                kl_eps = kl_eps + self.psi_iso_weight * self.psi_residual.isotropy_penalty()
            # gLasso MAP term: amortised over N (so glasso_lambda means the same
            # thing on every cohort) and applied OUTSIDE the beta/kl_warmup
            # schedule, since fading an L1 shrinkage in would leave Omega
            # unregularised exactly while it is being fit. Zero for the other
            # two modes, so this changes nothing for existing configs.
            cov_reg = amortise(self.psi_residual.penalty(), n_train, counts)
        else:
            kl_eps, cov_reg = counts.new_zeros(()), counts.new_zeros(())

        if self.zi_objective == "masked_multinomial":
            # Replace the ordinary LTN likelihood with the exact marginal under
            # the SAME Bernoulli-mask + renormalisation sampler used below in
            # _gated_props. Unlike the former taxon-wise add-on, this neither
            # double-scores zeros nor optimises a different generative process.
            if gate_logits is None:
                raise RuntimeError("masked_multinomial objective needs a learned gate")
            masked_log_lik = masked_composition_log_prob(
                counts, props, gate_logits, max_states=self.zi_max_states)
            masked_recon = w_mean(-masked_log_lik, recon_w)
            # Keep the established diagnostics schema: recon_abund is the
            # familiar ungated tree term and recon_pres is its exact mask-model
            # correction. Their sum is the true reconstruction objective.
            recon_pres = masked_recon - recon_abund
        else:
            if gate_logits is None:
                gate_logits = _fixed_gate_logits(self, s)
            recon_pres = zi_recon_term(counts, props, gate_logits, recon_w)

        kl_u = self._u_prior_kl(mu, logvar, u, u_factor, self.free_bits)
        kl_subj = amortise(kl_subj_raw, n_train, counts)
        sn_term, sn_ce, sn_acc = sn_head_loss(self, eps_vec, s)
        u_adv_term, u_adv_ce, u_adv_acc = u_adv_loss(self, u, s)
        depth_term, depth_nll, depth_recon, depth_kl, depth_sigma = depth_loss(
            self, counts, s, z=z, recon_w=recon_w)

        # eta_kl_weight (config, set by loader.build_vae; 1.0 = the plain ELBO):
        # an extra weight on the output residual's KL alone, so eta costs more
        # than u. train_treevae.py may move it per epoch (eta_kl_anneal).
        eta_w = getattr(self, "eta_kl_weight", 1.0)
        loss = assemble_loss(self, recon_abund + recon_pres, kl_u, kl_subj, kl_z,
                             beta, extra=eta_w * kl_eps + kl_batch_re) + cov_reg + sn_term + u_adv_term + depth_term
        return loss, diag_dict(loss, recon_abund, recon_pres, kl_u, kl_subj, kl_z,
                               zu_penalty, self.pz_scale, counts,
                               kl_eps=kl_eps + cov_reg, kl_batch_re=kl_batch_re,
                               batch_re_sqnorm=batch_re_sqnorm,
                               sn_ce=sn_ce, sn_acc=sn_acc,
                               u_adv_ce=u_adv_ce, u_adv_acc=u_adv_acc,
                               depth_nll=depth_nll, depth_recon=depth_recon,
                               depth_kl=depth_kl, depth_sigma=depth_sigma)

    def forward(self, counts, s=None, beta: float = 1.0, n_train: int = None, subj=None):
        return self.elbo(counts, s, beta, n_train, subj)

    def _gated_props(self, z, s, apply_gate, eps=None):
        h_dec = self.dec(z)
        # eps=None means "draw from the prior" (generate()'s default). Under
        # psi_hetero that prior is Sigma(z), so it needs h_dec -- computed
        # above, z-only, BEFORE eps can possibly widen it via psi_eps_to_mlp;
        # see _psi_cond's docstring for why that ordering is what keeps this
        # non-circular. A non-None eps here is an explicit override (e.g.
        # reconstruct()'s posterior-mean-or-zero, or a caller-supplied value).
        if eps is None and self.psi_residual is not None:
            eps = self.psi_residual.sample_prior(z.shape[0], z.device, cond=h_dec)

        if self.psi_dist == "dirichlet":
            (a, bb), gate_logits = self._psi_params(h_dec, s, eps)
            theta = torch.distributions.Beta(a, bb).sample()   # per-node split frac
            psi   = torch.logit(theta.clamp(1e-6, 1 - 1e-6))
        elif self.psi_dist == "gaussian":
            mean, gate_logits = self._psi_params(h_dec, s, eps)
            cond = self._psi_cond(h_dec, eps)
            psi  = self.psi_out_cov.sample(cond, mean)          # fresh two-stage draw
        else:  # "legacy"
            psi, gate_logits = self._psi_params(h_dec, s, eps)
            if eps is not None:
                psi = psi + eps

        props = tree_ratio_to_proportions(psi, self.left_mask, self.parent_mask)
        return _apply_zi_mask(props, _zi_gate_mask(self, s, gate_logits, apply_gate))

    @torch.no_grad()
    def generate(self, batch_id, n, mode="prior", vamp_counts=None, vamp_s=None,
                 return_counts=False, depth=None, apply_gate=True, cov_free=False,
                 psi_noise=True, **_ignored):
        """psi_noise: when the model has an explicit psi-space residual, draw eps
        from its prior N(0, Sigma) so generated samples carry the same correlated
        node-level noise as real data.  Ignored otherwise."""
        eps = (None if (self.psi_residual is not None and psi_noise)
               else (torch.zeros(n, self.n_nodes, device=self.left_mask.device)
                     if self.psi_residual is not None else None))
        return super().generate(batch_id, n, mode=mode, vamp_counts=vamp_counts,
                                vamp_s=vamp_s, return_counts=return_counts,
                                depth=depth, apply_gate=apply_gate,
                                cov_free=cov_free, eps=eps)

    @torch.no_grad()
    def reconstruct(self, counts, s=None, cov_free=True, apply_gate=True,
                    return_counts=False, depth=None, psi_noise=True, **_ignored):
        """``psi_noise=False`` zeroes out eps's OWN contribution (its posterior
        mean is used instead when True) -- but under psi_dist="gaussian" this
        does NOT make the returned props deterministic: _gated_props still
        draws a fresh sample from psi_out_cov regardless, by design (the same
        way TreeDMVAE/FlatDMVAE's reconstruct(), inherited unchanged from
        _CovVAEBase, always draws a fresh Beta/Dirichlet sample too -- neither
        conjugate family has a "point" reconstruction mode either). Under
        "dirichlet" likewise: psi_noise only controls eps's contribution to
        (a, b), never whether _gated_props samples theta ~ Beta(a, b)."""
        h = self._enc_hidden(counts, s)
        u = self._posterior_mean(h)
        z = u if cov_free else self._apply_uz(u, s, h=h, posterior=True)
        eps = None
        if self.psi_residual is not None:
            eps = (self.psi_residual.posterior(h)[0] if psi_noise
                   else counts.new_zeros(counts.shape[0], self.n_nodes))
        props = self._gated_props(z, s, apply_gate, eps=eps)
        props = self._tail(props)
        if return_counts:
            d = depth if depth is not None else self._resolve_depth(counts=counts)
            return props, emit_counts(self, props, d)
        return props


class FlatVAE(_CovVAEBase):
    """Tree-FREE baseline: identical machinery to TreeRatioVAE (encoder, u→z
    cross-attention, zero-inflation gate, VAMP generation) but with NO tree.

    The tree-ratio binomial likelihood is replaced by a flat softmax/Multinomial
    head over the K taxa directly — i.e. the logistic-normal (LN) model:
        encoder feature = CLR(counts)                 (B, K)
        decoder         → logits → p = softmax(logits)
        likelihood      = sum_k x_k log p_k           (Multinomial)
                        + the zero-inflation mixture on top
    Everything else matches TreeRatioVAE, so a side-by-side comparison isolates
    the effect of the tree.
    """

    def __init__(self, K, n_batches, latent_dim=16, hidden=128, n_layers=2,
                 count_depth=100_000, unconditional=False, uz_type="xattn1",
                 enc_cond="cov", loss_mode="elbo", kl_z_weight=1.0,
                 zu_prior_scale=0.0, learn_zu_prior_scale=False,
                 sn_head_weight=0.0,
                 u_adv_weight=0.0, u_adv_hidden=64, u_adv_n_layers=1,
                 u_adv_grl_lambda=1.0,
                 sample_mode="iid", n_subjects=0,
                 zero_inflated=True, zi_mode="per_sample",
                 zi_gate_source="batch", zi_objective="legacy_presence",
                 zi_max_states=65_536,
                 batch_taxon_present=None, batch_taxon_prev=None,
                 batch_depth_pool=None, batch_depth_pool_n=None,
                 # See TreeRatioVAE's identical argument / DEPTH_GEN_MODES.
                 depth_gen="empirical",
                 # "LN with a Poisson start" -- see TreeRatioVAE's identical
                 # argument. Off by default; what the ``pln`` ALIAS used to
                 # mean, distinct from the multivariate PLN now in pln.py.
                 poisson_depth=False, init_log_rate=0.0,
                 # See TreeRatioVAE's identical arguments / ENC_COV_MODES.
                 enc_cov="diag", enc_cov_rank=4,
                 uz_kwargs=None, latent_batch_re_mode="none",
                 latent_batch_re_hidden=64, latent_batch_re_layers=1,
                 latent_batch_re_embed_dim=16,
                 latent_batch_re_conditioner="mlp",
                 latent_batch_re_init_logvar=-4.0,
                 # ── logit_residual: FlatVAE's eps-equivalent stochastic
                 # latent, and logit_dist: what the flat logit vector actually
                 # IS downstream of it. FlatVAE had NEITHER before -- it was a
                 # pure point decoder (props = softmax(dec_logits(dec(z))),
                 # fully deterministic given z, despite the "LN" = Logistic
                 # Normal name). These mirror TreeRatioVAE's psi_residual/
                 # psi_dist axis exactly (see that class's constructor
                 # docstring block for the full design rationale), just over
                 # the K flat logits instead of the n_nodes tree log-odds --
                 # there is no tree here, so there is no branch-length-prior
                 # analog, and no logit_cov_effect (TreeRatioVAE's
                 # psi_cov_effect additive per-batch embedding): default OFF
                 # everywhere, so every existing FlatVAE config/checkpoint is
                 # silent about all of these and gets exactly today's
                 # behaviour, zero new parameters.
                 logit_explicit_effects: bool = False,
                 logit_noise_rank: int = 8,
                 # COVARIANCE PARAMETERIZATION of logit_residual -- see
                 # TreeRatioVAE's psi_cov / make_psi_residual.
                 logit_cov: str = "lowrank",
                 glasso_lambda: float = 10.0,
                 # Sigma as a function of z (HeteroLowRankCov) -- see
                 # TreeRatioVAE's psi_hetero.
                 logit_hetero: bool = False,
                 # "gaussian" (two-stage fresh draw, softmax(logit) after) or
                 # "dirichlet" (reuses FlatDMVAE's own machinery: dec_alpha +
                 # dirichlet_multinomial_log_prob). Only consulted when
                 # logit_explicit_effects=True.
                 logit_dist: str = "gaussian",
                 # Whether the realized eps additionally feeds INTO the head
                 # that computes logit_dist's parameters (dec_logits under
                 # "gaussian", dec_alpha under "dirichlet"). Requires
                 # logit_explicit_effects=True.
                 logit_eps_to_mlp: bool = False,
                 # Fitted prior on u -- shared scaffold, see _init_common.
                 u_prior: str = "standard",
                 u_prior_components: int = 8,
                 u_prior_min_logvar: float = -8.0):
        super().__init__()
        self._init_common(
            u_prior=u_prior, u_prior_components=u_prior_components,
            u_prior_min_logvar=u_prior_min_logvar,
            K=K, n_batches=n_batches, latent_dim=latent_dim, hidden=hidden,
            n_layers=n_layers, count_depth=count_depth, feature_dim=K,
            unconditional=unconditional, uz_type=uz_type, enc_cond=enc_cond,
            loss_mode=loss_mode, kl_z_weight=kl_z_weight,
            zu_prior_scale=zu_prior_scale,
            learn_zu_prior_scale=learn_zu_prior_scale,
            sn_head_weight=sn_head_weight,
            u_adv_weight=u_adv_weight, u_adv_hidden=u_adv_hidden,
            u_adv_n_layers=u_adv_n_layers, u_adv_grl_lambda=u_adv_grl_lambda,
            sample_mode=sample_mode,
            n_subjects=n_subjects, zero_inflated=zero_inflated, zi_mode=zi_mode,
            zi_gate_source=zi_gate_source, zi_objective=zi_objective,
            zi_max_states=zi_max_states,
            batch_taxon_present=batch_taxon_present,
            batch_taxon_prev=batch_taxon_prev,
            batch_depth_pool=batch_depth_pool,
            batch_depth_pool_n=batch_depth_pool_n,
            depth_gen=depth_gen,
            poisson_depth=poisson_depth, init_log_rate=init_log_rate,
            enc_cov=enc_cov, enc_cov_rank=enc_cov_rank,
            uz_kwargs=uz_kwargs,
            latent_batch_re_mode=latent_batch_re_mode,
            latent_batch_re_hidden=latent_batch_re_hidden,
            latent_batch_re_layers=latent_batch_re_layers,
            latent_batch_re_embed_dim=latent_batch_re_embed_dim,
            latent_batch_re_conditioner=latent_batch_re_conditioner,
            latent_batch_re_init_logvar=latent_batch_re_init_logvar)
        self.dec_logits = nn.Linear(hidden, K)

        self.logit_explicit_effects = bool(logit_explicit_effects)
        self.logit_hetero = bool(logit_hetero)
        if logit_explicit_effects and self.logit_hetero:
            if logit_cov == "glasso":
                raise ValueError(
                    "logit_cov='glasso' has no heteroscedastic form (its L1 "
                    "is on the precision). Use logit_hetero=False for the "
                    "glasso arm, or logit_cov='full' for an unpenalised "
                    "per-sample covariance.")
            hetero_rank = {"diag": 0, "lowrank": logit_noise_rank,
                           "full": K}.get(logit_cov)
            if hetero_rank is None:
                raise ValueError(f"logit_hetero: logit_cov must be "
                                 f"diag|lowrank|full, got {logit_cov!r}")
            self.logit_residual = HeteroLowRankCov(
                K, hidden, dec_hidden=hidden, rank=hetero_rank)
        elif logit_explicit_effects:
            self.logit_residual = make_psi_residual(
                logit_cov, K, hidden, rank=logit_noise_rank,
                glasso_lambda=glasso_lambda)
        else:
            self.logit_residual = None

        if logit_dist not in ("legacy", "gaussian", "dirichlet"):
            raise ValueError(
                f"logit_dist must be 'legacy'|'gaussian'|'dirichlet', "
                f"got {logit_dist!r}")
        self.logit_dist = logit_dist
        self.logit_eps_to_mlp = bool(logit_eps_to_mlp)
        _warn_inert_eps("logit", logit_dist, self.logit_eps_to_mlp,
                        logit_explicit_effects)
        if self.logit_eps_to_mlp and not logit_explicit_effects:
            raise ValueError(
                "logit_eps_to_mlp needs an eps latent to feed into the head "
                "(logit_explicit_effects=True) -- there is no eps to route "
                "anywhere when logit_explicit_effects=False.")
        if self.logit_eps_to_mlp and logit_dist == "legacy":
            raise ValueError(
                "logit_eps_to_mlp has no effect under logit_dist='legacy': eps "
                "is already added directly to the logits there "
                "(logits = mu(z) + eps), and 'legacy' has no separate "
                "mean/concentration head to route it into. "
                "(Mirrors TreeRatioVAE's psi_eps_to_mlp check exactly.)")

        self.logit_out_cov = None
        if logit_explicit_effects and logit_dist != "legacy":
            cond_dim = hidden + (K if self.logit_eps_to_mlp else 0)
            del self.dec_logits
            if logit_dist == "gaussian":
                # dec_logits now emits the MEAN of the two-stage draw, not
                # the final logits -- see TreeRatioVAE.decode's docstring for
                # the identical "mean, not yet sampled" caveat.
                self.dec_logits = nn.Linear(cond_dim, K)
                self.logit_out_cov = _ConditionalOutputCov(
                    K, cond_dim, rank=logit_noise_rank)
            else:  # "dirichlet" -- mirrors FlatDMVAE's dec_alpha exactly.
                self.dec_alpha = nn.Linear(cond_dim, K)

    @staticmethod
    def _clr(counts, eps=1e-6):
        p = counts / counts.sum(-1, keepdim=True).clamp_min(1.0)
        logp = torch.log(p.clamp_min(eps))
        return logp - logp.mean(-1, keepdim=True)

    def _feature(self, counts):
        return self._clr(counts)

    def _logit_cond(self, h_dec, eps):
        """See TreeRatioVAE._psi_cond -- identical role and identical
        non-circularity rationale (h_dec must stay z-only; logit_residual's
        own prior, under logit_hetero, is conditioned on this exact h_dec),
        just over the K flat logits instead of the n_nodes tree log-odds."""
        if self.logit_eps_to_mlp and eps is not None:
            return torch.cat([h_dec, eps], dim=-1)
        return h_dec

    def _logit_params(self, h_dec, s, eps):
        """(params, gate_logits) from an already-computed h_dec (=
        self.dec(z)). ``params`` is the logit vector under the point-decoder
        default, logit_dist="legacy" (the MEAN mu(z); the caller adds eps) or
        logit_dist="gaussian" (a MEAN -- not yet sampled), or the pre-softplus
        alpha input under "dirichlet". See TreeRatioVAE._psi_params for why
        this is factored out of decode()."""
        gl = self._gate_logits(s, h_dec)
        if not self.logit_explicit_effects:
            return self.dec_logits(h_dec), gl
        cond = self._logit_cond(h_dec, eps)
        if self.logit_dist == "dirichlet":
            alpha = F.softplus(self.dec_alpha(cond)) + _PSI_DIST_EPS
            return alpha, gl
        return self.dec_logits(cond), gl

    def decode(self, z, s=None, eps=None, return_hidden=False):
        """Returns (logits_or_mean, gate_logits) under the point-decoder
        default / logit_dist="gaussian", or (alpha, gate_logits) under
        logit_dist="dirichlet" -- with h_dec appended when ``return_hidden``.
        See TreeRatioVAE.decode's docstring for the full "mean, not a
        sample" caveat under "gaussian"; identical here.

        Under ``logit_dist="legacy"`` this returns the FULLY REALIZED logits,
        ``mu(z) + eps`` -- the logistic-normal model of thesis.tex sec 2.2.1,
        with eps ~ N(0, Sigma) drawn from ``logit_cov``. Exactly mirrors
        TreeRatioVAE.decode's own "legacy" branch."""
        h_dec = self.dec(z)
        out, gl = self._logit_params(h_dec, s, eps)
        if self.logit_dist == "legacy" and eps is not None:
            out = out + eps
        return (out, gl, h_dec) if return_hidden else (out, gl)

    def elbo(self, counts, s=None, beta=1.0, n_train=None, subj=None):
        h_enc = self._enc_hidden(counts, s)
        mu, logvar, u_factor = self._posterior(h_enc)
        u, recon_w = moe_shared_u(self, mu, logvar, subj, factor=u_factor)
        z, kl_z, zu_penalty, eps_vec = uz_z_and_penalty(self.uz, self.pz_scale, u, s)
        # h is the SAME encoder hidden state _posterior() just consumed --
        # q(r|x,u,b) and logit_residual's eps posterior both read it, and the
        # posterior covariance head does too, so there is exactly one encoder
        # forward pass per call.  (This used to recompute it conditionally; with
        # enc_cov the hidden state is needed unconditionally anyway.)
        h = h_enc
        z, kl_batch_re, batch_re_sqnorm = self._apply_latent_batch_re(
            z, u, s, h=h, posterior=True, sample=True)
        z, kl_subj_raw = add_subject_re(self, z, subj)

        # eps keeps its exact posterior/prior/KL role regardless of
        # logit_dist -- see TreeRatioVAE.elbo's identical comment.
        if self.logit_residual is not None:
            eps_mu, eps_logvar = self.logit_residual.posterior(h)
            eps    = self.logit_residual.sample(eps_mu, eps_logvar)
        else:
            eps = None

        h_dec = self.dec(z)
        if self.logit_explicit_effects and self.logit_dist == "dirichlet":
            alpha, gate_logits = self._logit_params(h_dec, s, eps)
            # Closed-form Dirichlet-Multinomial marginal -- no sampling at
            # training time, exactly mirroring FlatDMVAE.elbo.
            recon_abund = w_mean(-dirichlet_multinomial_log_prob(counts, alpha), recon_w)
            props       = alpha / alpha.sum(-1, keepdim=True)
        else:
            if self.logit_explicit_effects and self.logit_dist == "legacy":
                # THE logistic-normal: logits = mu(z) + eps, eps ~ N(0, Sigma).
                # Sigma is whatever logit_cov names (diag/lowrank/full/glasso),
                # so this is the arm the covariance axis actually moves.
                logits, gate_logits = self._logit_params(h_dec, s, eps)
                if eps is not None:
                    logits = logits + eps
            elif self.logit_explicit_effects:   # "gaussian"
                mean, gate_logits = self._logit_params(h_dec, s, eps)
                # THE fresh, two-stage draw -- see _ConditionalOutputCov and
                # TreeRatioVAE.elbo's identical comment.
                cond   = self._logit_cond(h_dec, eps)
                logits = self.logit_out_cov.sample(cond, mean)
            else:                              # today's point decoder
                logits, gate_logits = self._logit_params(h_dec, s, None)
            logp        = F.log_softmax(logits, dim=-1)
            recon_abund = w_mean(-(counts * logp).sum(-1), recon_w)   # Multinomial NLL
            props       = logp.exp()

        if self.logit_residual is not None:
            kl_eps  = self.logit_residual.kl(eps_mu, eps_logvar, cond=h_dec)
            cov_reg = amortise(self.logit_residual.penalty(), n_train, counts)
        else:
            kl_eps, cov_reg = counts.new_zeros(()), counts.new_zeros(())

        if gate_logits is None:
            gate_logits = _fixed_gate_logits(self, s)
        recon_pres = zi_recon_term(counts, props, gate_logits, recon_w)

        kl_u = self._u_prior_kl(mu, logvar, u, u_factor)
        kl_subj = amortise(kl_subj_raw, n_train, counts)
        sn_term, sn_ce, sn_acc = sn_head_loss(self, eps_vec, s)
        u_adv_term, u_adv_ce, u_adv_acc = u_adv_loss(self, u, s)
        depth_term, depth_nll, depth_recon, depth_kl, depth_sigma = depth_loss(
            self, counts, s, z=z, recon_w=recon_w)

        loss = assemble_loss(self, recon_abund + recon_pres, kl_u, kl_subj, kl_z,
                             beta, extra=kl_eps + kl_batch_re) + cov_reg + sn_term + u_adv_term + depth_term
        return loss, diag_dict(loss, recon_abund, recon_pres, kl_u, kl_subj, kl_z,
                               zu_penalty, self.pz_scale, counts,
                               kl_eps=kl_eps + cov_reg, kl_batch_re=kl_batch_re,
                               batch_re_sqnorm=batch_re_sqnorm,
                               sn_ce=sn_ce, sn_acc=sn_acc,
                               u_adv_ce=u_adv_ce, u_adv_acc=u_adv_acc,
                               depth_nll=depth_nll, depth_recon=depth_recon,
                               depth_kl=depth_kl, depth_sigma=depth_sigma)

    def forward(self, counts, s=None, beta=1.0, n_train=None, subj=None):
        return self.elbo(counts, s, beta, n_train, subj)

    def _gated_props(self, z, s, apply_gate, eps=None):
        h_dec = self.dec(z)
        # eps=None means "draw from the prior" (generate()'s default path,
        # inherited unchanged from _CovVAEBase since FlatVAE has no generate()
        # override). See TreeRatioVAE._gated_props's identical comment for
        # why this must be computed BEFORE eps can widen h_dec via
        # logit_eps_to_mlp.
        if eps is None and self.logit_residual is not None:
            eps = self.logit_residual.sample_prior(z.shape[0], z.device, cond=h_dec)

        if self.logit_explicit_effects and self.logit_dist == "dirichlet":
            alpha, gate_logits = self._logit_params(h_dec, s, eps)
            props = torch.distributions.Dirichlet(alpha).sample()
        else:
            if self.logit_explicit_effects and self.logit_dist == "legacy":
                logits, gate_logits = self._logit_params(h_dec, s, eps)
                if eps is not None:
                    logits = logits + eps
            elif self.logit_explicit_effects:   # "gaussian"
                mean, gate_logits = self._logit_params(h_dec, s, eps)
                cond   = self._logit_cond(h_dec, eps)
                logits = self.logit_out_cov.sample(cond, mean)   # fresh two-stage draw
            else:                              # today's point decoder
                logits, gate_logits = self._logit_params(h_dec, s, None)
            props = F.softmax(logits, dim=-1)

        return _apply_zi_mask(props, _zi_gate_mask(self, s, gate_logits, apply_gate))

    @torch.no_grad()
    def reconstruct(self, counts, s=None, cov_free=True, apply_gate=True,
                    return_counts=False, depth=None, logit_noise=True, **_ignored):
        """Only needed once logit_residual exists: the inherited
        ``_CovVAEBase.reconstruct`` never passes an ``eps`` kwarg, so
        ``_gated_props`` would otherwise source eps from its PRIOR (as
        generation does) rather than from the posterior informed by the
        actual sample being reconstructed. Mirrors TreeRatioVAE.reconstruct
        exactly (posterior MEAN when logit_noise, fixed zero otherwise) --
        see that method's docstring for why logit_noise=False does NOT make
        props deterministic under logit_dist="gaussian"/"dirichlet"."""
        h = self._enc_hidden(counts, s)
        u = self._posterior_mean(h)
        z = u if cov_free else self._apply_uz(u, s, h=h, posterior=True)
        eps = None
        if self.logit_residual is not None:
            eps = (self.logit_residual.posterior(h)[0] if logit_noise
                   else counts.new_zeros(counts.shape[0], self.K))
        props = self._gated_props(z, s, apply_gate, eps=eps)
        props = self._tail(props)
        if return_counts:
            d = depth if depth is not None else self._resolve_depth(counts=counts)
            return props, emit_counts(self, props, d)
        return props

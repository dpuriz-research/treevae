"""
treevae/pln.py — the Poisson log-normal family, as the papers define it.

    PLN       Chiquet/Mariadassou/Robin, as thesis.tex sec 2.2.3 states it
    PLN-Tree  Chaussard, Bonnet, Gassiat & Le Corff, arXiv 2406.17361,
              "Tree-based variational inference for Poisson log-normal models"

WHAT MAKES THIS FAMILY DIFFERENT FROM EVERY OTHER MODEL HERE
------------------------------------------------------------
LN/LTN and DM/DTM model a COMPOSITION and take the sequencing depth N from the
data (``count_depth``), or bootstrap it from the batch's real depths at
generation time.  The PLN family models ABSOLUTE counts: N = sum_k X_k is a
consequence of the model, never an input to it.

    PLN       phi ~ N(mu(z), Sigma),        X_k | phi ~ Poisson(exp(phi_k))
    PLN-Tree  Z^1 ~ N(mu_1(z), Sigma_1),    X^1 | Z^1 ~ Poisson(exp(Z^1))
              Z^{l+1} | Z^l ~ N(mu_{theta_{l+1}}(Z^l, z), Sigma_{theta_{l+1}}(Z^l, z))
              (X_j^{l+1})_{j in C_k} | X_k^l, Z^{l+1}
                    ~ Multinomial(X_k^l, softmax((Z_j^{l+1})_{j in C_k}))

NOT "LN/LTN WITH A POISSON START" — THAT IS A DIFFERENT MODEL, AND IT IS STILL HERE
-----------------------------------------------------------------------------------
Until 2026-09-08 this module implemented the aliases ``pln``/``pln_tree`` by
subclassing ``FlatVAE``/``TreeRatioVAE`` and bolting on a SCALAR log-total head:
a composition from the LN/LTN decoder, and, independently of it,
``phi_0 | z ~ N(mu_0(z), sigma_0^2)``, ``N | phi_0 ~ Poisson(exp(phi_0))``.
Independent Poissons do factorise exactly into a total and a composition, so
that model has an independent-Poisson likelihood at fixed rates -- but its
PRIOR is a scalar Poisson-lognormal total times a logistic-normal composition,
and phi_0 is a free latent rather than ``log sum_k exp(phi_k)`` of the same
K-vector.  The K taxon log-rates are therefore NOT jointly Gaussian, which is
the one assumption both papers are built on.

That model is worth having -- it is the clean one-factor "is N modelled or
conditioned on?" contrast against LN/LTN -- so it did not go away: it is now
``poisson_depth=True`` on ``TreeRatioVAE``/``FlatVAE`` (``PoissonTotal`` lives
in ``depth.py``).  The names ``pln``/``pln_tree`` belong to the models above.

HOW THE PAPERS' MODELS SIT INSIDE THIS REPO'S VAE
-------------------------------------------------
Both papers fit ONE latent Gaussian layer (or chain) per sample with no
amortizing latent above it.  Here that layer sits under this project's MrVI-
style conditioning contract: the encoder is FiLM-conditioned on the batch, the
batch effect travels through the u->z residual, and the decoder is
covariate-free -- so ``mu(z)`` (PLN) and ``mu_theta(., z)`` (PLN-Tree) are the
papers' mean functions with this repo's batch-corrected latent supplying the
per-sample mean.  Sigma is the papers' own object in both cases: PLN takes the
whole diag/lowrank/full/glasso family over the K log-rates (``phi_cov``), and
PLN-Tree parameterises one covariance per layer transition (``chain_cov``).

DEVIATIONS FROM arXiv 2406.17361, STATED PLAINLY
-------------------------------------------------
* Layers here are the LEVELS OF THE BINARY PHYLOGENY (``tree.tree_levels``), not
  taxonomic ranks -- this repo's rank machinery was archived on 2026-08-20.  The
  root layer is a single node, so ``X^1`` is the total count N and the
  multinomial splits are the binomial splits LTN already implements; a leaf
  reached at level l simply stops (it has no children to split into).
* The paper's identifiability projection ``P^l = I - 11^T/|C_k|`` is BUILT IN
  rather than applied afterwards: each split emits one log-odds psi and the
  children's coordinates are ``[psi/2, -psi/2]``, which is exactly the
  projection of a binary sibling group, so the chain is parameterised directly
  in the identifiable coordinates.
* Inference follows the paper's residual amortized BACKWARD structure -- a
  forward RNN over the per-level observations giving ``E^l``, then Gaussian
  factors ``q(Z^l | Z^{l+1}, E^l, X^l)`` sampled from the deepest layer up --
  but the ELBO's latent term is the single-sample estimate
  ``log q(Z|X) - log p(Z|z)`` rather than a layer-wise analytic KL, because the
  forward prior and the backward posterior factorise in opposite orders.  The
  paper's closed-form first-layer M-step updates are likewise not used: this
  model is trained by SGD jointly with the encoder, like every other model here.
"""

from __future__ import annotations

import math

import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F

from .depth import (MAX_LOG_RATE, PoissonTotal, poisson_log_prob,  # noqa: F401
                    poisson_log_prob_sum)
from .model import (_CovVAEBase, emit_counts, add_subject_re, amortise, assemble_loss,
                    diag_dict, make_psi_residual, moe_shared_u, sn_head_loss,
                    u_adv_loss, uz_z_and_penalty, w_mean)
from .tree import (empirical_psi, ltn_log_likelihood, sample_counts,
                   tree_levels, tree_ratio_to_proportions)

#: Covariance shapes the PLN-Tree chain transitions can take.  "glasso" is
#: deliberately absent: its L1 shrinkage is a prior on a PRECISION matrix, which
#: is a statement about one global covariance, not about a per-layer transition
#: kernel decoded from the previous layer.  Use "full" for an unpenalised
#: layer covariance.
CHAIN_COV_MODES = ("diag", "lowrank", "full")

#: Clamp on decoded log-variances inside the chain: exp(+-10) spans 1e-5..2e4
#: per coordinate, far wider than node log-odds ever need, and keeps a badly
#: initialised transition from producing an inf/NaN log_prob.
MIN_CHAIN_LOGVAR, MAX_CHAIN_LOGVAR = -10.0, 10.0

#: Small non-zero init for a low-rank covariance factor.  NOT zero: a
#: Gaussian's log-density depends on the factor only through ``F F^T``, so
#: every gradient w.r.t. it vanishes identically at F = 0 -- the same dead-L
#: trap ``HeteroLowRankCov`` documents and was measured to have fallen into.
FACTOR_INIT_SCALE = 0.01


class _ChainGaussian(nn.Module):
    """One Gaussian factor ``N(m(x), Sigma(x))`` of the PLN-Tree chain.

    Used for BOTH halves of the model, which is what keeps the prior and the
    posterior structurally comparable: a generative transition is this module
    reading ``[Z^l, h_dec]``; a variational factor is this module reading
    ``[Z^{l+1}, E^l, X^l-embedding]``.

    ``cov`` selects the shape of Sigma -- diagonal, low-rank-plus-diagonal, or
    a full Cholesky.  A one-dimensional factor (the root layer) is forced to
    "diag": a 1x1 covariance has no off-diagonal to parameterise, and both
    alternatives would add parameters that cannot move the density.
    """

    def __init__(self, d_in: int, n_out: int, hidden: int, cov: str = "diag",
                 rank: int = 4, init_mean_bias: float = 0.0,
                 init_logvar_bias: float = 0.0):
        super().__init__()
        if cov not in CHAIN_COV_MODES:
            raise ValueError(f"chain_cov must be one of {CHAIN_COV_MODES}, "
                             f"got {cov!r}")
        self.n_out = int(n_out)
        self.cov = "diag" if n_out <= 1 else cov
        self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU())
        self.mean = nn.Linear(hidden, n_out)
        self.logvar = nn.Linear(hidden, n_out)
        # The MEAN head keeps its default init on purpose. Zeroing it would
        # leave the body (and, through it, the whole inference RNN and the
        # decoder trunk) with an EXACTLY zero gradient at initialisation --
        # d loss/d body = mean.W^T (...) + logvar.W^T (...) -- so nothing
        # upstream of these heads would learn until the heads themselves had
        # moved. Only the LOG-VARIANCE head is zeroed, which fixes the initial
        # scale at exp(bias) without cutting the path (mean.W is nonzero).
        nn.init.constant_(self.mean.bias, float(init_mean_bias))
        nn.init.zeros_(self.logvar.weight)
        nn.init.constant_(self.logvar.bias, float(init_logvar_bias))
        self.rank = 0
        if self.cov == "lowrank":
            self.rank = max(1, min(int(rank), n_out))
            self.factor = nn.Linear(hidden, n_out * self.rank)
            nn.init.normal_(self.factor.weight, std=FACTOR_INIT_SCALE / math.sqrt(hidden))
            nn.init.normal_(self.factor.bias, std=FACTOR_INIT_SCALE)
        elif self.cov == "full":
            # Strictly-lower entries of the Cholesky factor. Zero-init is SAFE
            # here (unlike the low-rank factor above): with scale_tril the
            # density is degree 1 in the off-diagonals through the triangular
            # solve, so their gradient is non-zero at zero and training starts
            # at the diagonal model without being stuck there.
            self.n_strict = n_out * (n_out - 1) // 2
            self.tril = nn.Linear(hidden, self.n_strict)
            nn.init.zeros_(self.tril.weight)
            nn.init.zeros_(self.tril.bias)
            self.register_buffer("_tril_idx",
                                 torch.tril_indices(n_out, n_out, offset=-1),
                                 persistent=False)

    def dist(self, x) -> D.Distribution:
        h = self.body(x)
        mean = self.mean(h)
        logvar = self.logvar(h).clamp(MIN_CHAIN_LOGVAR, MAX_CHAIN_LOGVAR)
        if self.cov == "diag":
            return D.Independent(D.Normal(mean, (0.5 * logvar).exp()), 1)
        if self.cov == "lowrank":
            # The factor is BOUNDED RELATIVE TO THE DIAGONAL (2026-09-11), the
            # same asymmetry that made chain_cov="full" untrainable: the
            # diagonal is clamped through logvar, the factor head was not.
            #
            # LowRankMultivariateNormal Choleskys the capacitance matrix
            # K = I + F^T D^-1 F, which is PD in exact arithmetic. But when a
            # tree level has FEWER SPLITS THAN THE RANK -- and deep levels of a
            # binary tree have 1-3 splits against chain_rank=8 -- F^T D^-1 F is
            # rank-deficient, so K owes its positive-definiteness entirely to
            # the I. Once F is large that I is lost in float32 and the Cholesky
            # fails on a zero minor. Measured: n_out=3, rank=8 fails at |F|>=1e3,
            # while n_out>=rank is fine at any scale. It killed the h2 scoring of
            # disease/healthy plntree_lowrank cells outright and is LATENT in
            # every other one.
            #
            # tanh(F) * sqrt(d) / sqrt(rank) bounds each F^T D^-1 F entry at
            # O(n_out/rank), so K stays within a small factor of I. Capping the
            # rank at n_out would be the structural fix, but it changes
            # factor's output width and would strand every plntree_lowrank
            # checkpoint; this does not touch the state dict.
            fac = self.factor(h).view(-1, self.n_out, self.rank)
            d = logvar.exp()
            fac = (torch.tanh(fac) * d.sqrt().unsqueeze(-1)
                   / math.sqrt(self.rank))
            return D.LowRankMultivariateNormal(mean, cov_factor=fac,
                                               cov_diag=d)
        # Off-diagonals are BOUNDED RELATIVE TO THEIR OWN ROW'S DIAGONAL
        # (2026-09-08). Before this they were the raw linear output, unbounded,
        # while the diagonal was clamped through logvar -- and that asymmetry is
        # what made chain_cov="full" untrainable. With the diagonal at its floor
        # exp(0.5*MIN_CHAIN_LOGVAR) and off-diagonals of merely 0.1, a 70-node
        # level gives cond(scale_tril) ~ 2e10 and log_prob = NaN; the NaN then
        # reaches the parameters through the backward pass and surfaces one step
        # later as a NaN eps inside the u->z conditioner. Measured 5/5 failures,
        # one per cohort, on this arm alone.
        #
        # The bound is d_i / sqrt(n_out), NOT d_i. Bounding by the diagonal
        # alone is insufficient: a unit-lower-triangular matrix whose entries
        # approach +-1 has an inverse whose entries grow like 2^k down the rows,
        # so at a 139-node level cond(L) still reaches 1e9. Measured, with
        # entries drawn at the bound: |L_ij| <= d_i gives cond 2.4e8 (n=70) and
        # 1.1e9 (n=139); |L_ij| <= d_i/sqrt(n) gives cond 5.9 and 6.5. The
        # latter is what keeps the Cholesky solve inside float32's ~7 digits.
        #
        # "full" still nests "diag" exactly at tanh -> 0, and self.tril is
        # zero-initialised, so training STARTS at diag exactly as before.
        d = (0.5 * logvar).exp()
        scale = mean.new_zeros(mean.shape[0], self.n_out, self.n_out)
        scale[:, range(self.n_out), range(self.n_out)] = d
        i, j = self._tril_idx
        scale[:, i, j] = (torch.tanh(self.tril(h)) * d[:, i]
                          / math.sqrt(self.n_out))
        return D.MultivariateNormal(mean, scale_tril=scale)


class _PLNCommon(_CovVAEBase):
    """Scaffold shared by the two PLN models.

    Holds the two things that separate this family from every other model in
    the repo: it is GATE-FREE by construction, and it OWNS the sequencing
    depth instead of taking it from the data.
    """

    def _init_pln(self, *, feature_dim, zero_inflated=False, **common):
        if zero_inflated:
            raise ValueError(
                "the PLN family is gate-free by construction: the Poisson "
                "likelihood generates its own zeros (a taxon with a small rate "
                "is simply not observed), so an external zero-inflation gate "
                "double-suppresses exactly the way it does for DM/DTM. Set "
                "zero_inflated=false.")
        # GENERATION-TIME depth laws (added for the root-count ablation's two
        # Poisson arms). A FITTED second depth model is still refused -- it would
        # put two terms on the same observed N -- but the arms do not need one:
        # they ask what law N is DRAWN from, which is a generation-time question.
        # So these replace the total that ``_gated_props`` drew and leave the
        # likelihood exactly as it was; ``depth_gen`` is kept at "empirical"
        # downstream so ``model.depth_loss`` stays identically 0 and ``elbo`` is
        # bit-identical. Same precedent as the tail-temperature transform.
        #   "poisson"           N ~ Poisson(lambda_b), lambda_b = that batch's
        #                       mean real depth. No z, matching the per-batch arm
        #                       the other four families run.
        depth_gen = common.pop("depth_gen", "empirical")
        if depth_gen not in PLN_DEPTH_LAWS:
            raise ValueError(
                f"depth_gen={depth_gen!r} is not available for the PLN family; "
                f"choose one of {PLN_DEPTH_LAWS}. A fitted second depth model "
                "(poisson_depth=True) stays refused: pln/pln_tree already model "
                "N, so it would score the same N twice.")
        self.gen_depth_law = depth_gen
        common["depth_gen"] = "empirical"
        self._init_common(feature_dim=feature_dim, zero_inflated=False, **common)
        # Set by _gated_props, consumed by _resolve_depth -- see that method.
        self._pending_depth = None

    # ── depth ────────────────────────────────────────────────────────────────
    def _resolve_depth(self, *, counts=None, n=None, batch_id=None, z=None, s=None):
        """N is MODELLED here, so generation never touches the batch's empirical
        depth pool.

        The drawn N and the drawn composition have to come from the SAME latent
        draw -- in PLN they are two functions of one phi (``N ~ Poisson(sum_k
        exp(phi_k))``), in PLN-Tree the root layer of one chain -- so
        ``_gated_props`` stashes the depth it just drew and this method consumes
        it.  ``_CovVAEBase.generate`` calls the two back to back, which is what
        makes the hand-off well defined; a stash is cleared when read and
        overwritten on every ``_gated_props`` call, so a stale one cannot be
        picked up later.

        RECONSTRUCTION still reuses the input row's own observed N, exactly as
        every other family does: a reconstruction conditions on a real sample,
        whose depth is observed, and asking the model to re-invent it would make
        a reconstruction metric a test of the depth model instead.
        """
        pending, self._pending_depth = self._pending_depth, None
        if counts is not None:
            return counts.sum(-1, keepdim=True)
        if pending is not None and (n is None or pending.shape[0] == n):
            law = getattr(self, "gen_depth_law", "empirical")
            if law != "empirical" and batch_id is not None:
                return self._draw_depth_law(law, pending, batch_id)
            return pending
        raise RuntimeError(
            f"{type(self).__name__} generates N jointly with the composition, "
            "so _resolve_depth must be reached through generate()/reconstruct() "
            "(which call _gated_props first). Got no stashed draw and no counts.")

    def _batch_depth_moments(self, batch_id):
        """(mean, sd) of that batch's REAL depths, from the bundle's pool.

        The pool is a ``persistent=False`` buffer rebuilt from the bundle at
        every ``build_vae``, and ``batch_depth_pool_n`` is the real per-batch
        count so the mean never averages in the dense padding.
        """
        pool = getattr(self, "batch_depth_pool", None)
        n_b = getattr(self, "batch_depth_pool_n", None)
        if pool is None or n_b is None or int(n_b[batch_id]) < 2:
            raise RuntimeError(
                f"depth_gen={self.gen_depth_law!r} needs the target batch's real "
                "depth pool to set its rate, so the cell must be built on a "
                "real-depth cohort (count_depth='n_reads'/'observed'). Batch "
                f"{batch_id} has no usable pool.")
        vals = pool[batch_id, :int(n_b[batch_id])].double()
        return vals.mean(), vals.std()

    def _draw_depth_law(self, law, pending, batch_id):
        """Replace the drawn total with the batch-wide Poisson rate. Composition
        is untouched, so this changes what N is, not what the model fitted.
        ``poisson_global`` uses ONE rate, the mean real depth over every batch."""
        if law == "poisson_global":
            pool, n_b = self.batch_depth_pool, self.batch_depth_pool_n
            total = sum(float(pool[b, :int(n_b[b])].double().sum()) for b in range(len(n_b)))
            mean = torch.tensor(total / max(1, int(n_b.sum())), dtype=torch.float64)
            rate = mean.clamp_min(1.0).expand(pending.shape)
            drawn = torch.poisson(rate.clamp(1.0, 1e12))
            return drawn.clamp_min(1.0).to(pending.dtype).reshape(pending.shape)
        mean, _ = self._batch_depth_moments(batch_id)
        # N ~ Poisson(lambda_b): one rate per batch, independent of z. lambda_b
        # is the batch's mean real depth = the closed-form Poisson MLE the other
        # four families reach through the objective.
        rate = mean.clamp_min(1.0).expand(pending.shape)
        drawn = torch.poisson(rate.clamp(1.0, 1e12))
        return drawn.clamp_min(1.0).to(pending.dtype).reshape(pending.shape)

    @staticmethod
    def _draw_total(log_rate):
        """N ~ Poisson(exp(log_rate)), as a ``(B, 1)`` depth for sample_counts.

        Floored at 1 read: a zero-count row carries no composition at all and
        every downstream metric in the suite (richness, CLR, Bray-Curtis)
        divides by the total.
        """
        rate = log_rate.clamp(max=MAX_LOG_RATE).exp().clamp(1.0, 1e12)
        return torch.poisson(rate).clamp_min(1.0).reshape(-1, 1)


#: Generation-time laws for the total N in the PLN family. "empirical" is the
#: family default (N comes from the same latent draw as the composition); the
#: other two are the root-count ablation's per-batch and log-normal arms, and
#: neither adds a term to the objective.
PLN_DEPTH_LAWS = ("empirical", "poisson", "poisson_global")


class PLNVAE(_PLNCommon):
    """PLN: the multivariate Poisson log-normal, ``pln`` in the catalogue.

        phi_n = mu_phi(z_n) + eps_n,   eps_n ~ N(0, Sigma)
        X_nk | phi_n ~ Poisson(exp(phi_nk))          independently over taxa

    The K taxon log-rates are jointly Gaussian, which is the model's defining
    assumption and the thing its predecessor in this file did not have.  ``Sigma``
    is the paper's covariance and takes the repo's whole covariance family
    through ``phi_cov`` (diag / lowrank / full / glasso, ``make_psi_residual``),
    so the section-3.3.1 covariance axis applies to it unchanged.

    Counts are ABSOLUTE: nothing is normalised, no softmax is taken, and the
    total is not an input.  For the evaluation suite -- which speaks
    compositions and depths -- the exact Poisson factorisation is used:
    ``N ~ Poisson(sum_k exp(phi_k))`` with ``X | N ~ Multinomial(N,
    softmax(phi))`` is the SAME law as K independent Poissons, so
    ``_gated_props`` returns ``softmax(phi)`` and stashes that N.

    Its one-factor contrast is ``flat`` (LN): same encoder, same u->z residual,
    same covariance family, likelihood Poisson-on-counts instead of
    multinomial-on-a-composition.
    """

    def __init__(self, *, phi_cov: str = "lowrank", phi_noise_rank: int = 8,
                 glasso_lambda: float = 10.0, init_log_rate: float = 0.0,
                 free_bits: float = 0.0, **common):
        super().__init__()
        K, hidden = common["K"], common["hidden"]
        # The encoder feature must carry the ABSOLUTE scale: CLR (LN's feature)
        # divides the total out, and this model has to explain it.
        self._init_pln(feature_dim=K, **common)
        self.free_bits = float(free_bits)
        self.phi_cov_mode = phi_cov
        self.dec_phi = nn.Linear(hidden, K)
        # Start every taxon at the cohort's mean per-taxon rate, so the Poisson
        # term does not spend its first epochs travelling orders of magnitude
        # (cMD rows reach 4.8e8 reads over ~150 taxa). BIAS only -- a zeroed
        # weight would also zero the gradient reaching the decoder trunk and
        # the u->z conditioner at step 0 (see _ChainGaussian's identical note).
        nn.init.constant_(self.dec_phi.bias, float(init_log_rate) - math.log(K))
        self.phi_residual = make_psi_residual(
            phi_cov, K, hidden, rank=phi_noise_rank, glasso_lambda=glasso_lambda)

    def _feature(self, counts):
        return torch.log1p(counts)

    def decode(self, z, s=None, eps=None, return_hidden=False):
        """The log-rate vector phi = mu_phi(z) [+ eps].  COVARIATE-FREE: s is
        accepted for interface compatibility and never read."""
        h_dec = self.dec(z)
        phi = self.dec_phi(h_dec)
        if eps is not None:
            phi = phi + eps
        phi = phi.clamp(max=MAX_LOG_RATE)
        return (phi, None, h_dec) if return_hidden else (phi, None)

    def elbo(self, counts, s=None, beta: float = 1.0, n_train: int = None, subj=None):
        h = self._enc_hidden(counts, s)
        mu, logvar, u_factor = self._posterior(h)
        u, recon_w = moe_shared_u(self, mu, logvar, subj, factor=u_factor)
        z, kl_z, zu_penalty, eps_vec = uz_z_and_penalty(self.uz, self.pz_scale, u, s)
        z, kl_batch_re, batch_re_sqnorm = self._apply_latent_batch_re(
            z, u, s, h=h, posterior=True, sample=True)
        z, kl_subj_raw = add_subject_re(self, z, subj)

        eps_mu, eps_logvar = self.phi_residual.posterior(h)
        eps = self.phi_residual.sample(eps_mu, eps_logvar)
        phi, _ = self.decode(z, s, eps=eps)

        # The FULL independent-Poisson log-likelihood of the absolute counts,
        # summed in float64 (a cMD row contributes K terms of order 1e8).
        recon_abund = w_mean(-poisson_log_prob_sum(counts, phi), recon_w)
        kl_eps = self.phi_residual.kl(eps_mu, eps_logvar)
        cov_reg = amortise(self.phi_residual.penalty(), n_train, counts)

        kl_u = self._u_prior_kl(mu, logvar, u, u_factor, self.free_bits)
        kl_subj = amortise(kl_subj_raw, n_train, counts)
        sn_term, sn_ce, sn_acc = sn_head_loss(self, eps_vec, s)
        u_adv_term, u_adv_ce, u_adv_acc = u_adv_loss(self, u, s)

        # Diagnostic only: the total is not a separate term of this objective
        # (it is implied by the K rates), but its fit is what separates PLN
        # from a composition model, so it is reported like one.
        with torch.no_grad():
            depth_nll = -poisson_log_prob(counts.sum(-1),
                                          torch.logsumexp(phi, dim=-1)).mean()

        loss = assemble_loss(self, recon_abund, kl_u, kl_subj, kl_z, beta,
                             extra=kl_eps + kl_batch_re) + cov_reg + sn_term + u_adv_term
        zero = counts.new_zeros(())
        return loss, diag_dict(loss, recon_abund, zero, kl_u, kl_subj, kl_z,
                               zu_penalty, self.pz_scale, counts,
                               kl_eps=kl_eps + cov_reg, kl_batch_re=kl_batch_re,
                               batch_re_sqnorm=batch_re_sqnorm,
                               sn_ce=sn_ce, sn_acc=sn_acc,
                               u_adv_ce=u_adv_ce, u_adv_acc=u_adv_acc,
                               depth_nll=depth_nll.double())

    def forward(self, counts, s=None, beta: float = 1.0, n_train: int = None, subj=None):
        return self.elbo(counts, s, beta, n_train, subj)

    def _gated_props(self, z, s, apply_gate, eps=None):
        """The composition implied by the drawn rates, plus the N that goes with
        it (stashed for ``_resolve_depth``).  ``apply_gate`` is accepted and
        ignored: this family has no gate (see ``_init_pln``)."""
        if eps is None:
            eps = self.phi_residual.sample_prior(z.shape[0], z.device)
        phi, _ = self.decode(z, s, eps=eps)
        self._pending_depth = self._draw_total(torch.logsumexp(phi, dim=-1))
        return F.softmax(phi, dim=-1)

    @torch.no_grad()
    def reconstruct(self, counts, s=None, cov_free=True, apply_gate=True,
                    return_counts=False, depth=None, phi_noise=True, **_ignored):
        """Reconstruct from the posterior: eps comes from q(eps|x), not from the
        generation prior.  ``phi_noise=False`` uses eps = 0 instead of its
        posterior mean."""
        h = self._enc_hidden(counts, s)
        u = self._posterior_mean(h)
        z = u if cov_free else self._apply_uz(u, s, h=h, posterior=True)
        eps = (self.phi_residual.posterior(h)[0] if phi_noise
               else counts.new_zeros(counts.shape[0], self.K))
        props = self._gated_props(z, s, apply_gate, eps=eps)
        props = self._tail(props)
        if return_counts:
            d = depth if depth is not None else self._resolve_depth(counts=counts)
            return props, emit_counts(self, props, d)
        return props


class PLNTreeVAE(_PLNCommon):
    """PLN-Tree (arXiv 2406.17361), ``pln_tree`` in the catalogue.

    A latent Gaussian Markov chain down the LEVELS of the phylogeny, with the
    counts split multinomially between levels:

        Z^1        ~ N(mu_1(z), sigma_1^2)          the root log-rate
        X^1 | Z^1  ~ Poisson(exp(Z^1))              == the total N
        Z^{l+1}|Z^l~ N(mu_theta(Z^l, z), Sigma_theta(Z^l, z))
        split at node k: Binomial(X_k^l, sigmoid(psi_k)),  psi_k = Z_left - Z_right

    On a binary tree the multinomial split IS the binomial split LTN already
    implements, so the observation model is ``ltn_log_likelihood`` on the
    assembled psi plus one Poisson term at the root -- and the DIFFERENCE from
    LTN is precisely the paper's contribution: psi is generated by a Markov
    chain down the levels whose first layer is the absolute total, instead of
    one joint Gaussian over all nodes with the total conditioned on.

    The chain is parameterised in the paper's identifiable coordinates
    (children of a split carry ``[psi/2, -psi/2]``, which is ``P^l`` applied to
    a binary sibling group), and inference follows the paper's residual
    amortized backward recurrent posterior.  See the module docstring for the
    full list of deviations.
    """

    def __init__(self, *, n_nodes, left_mask, parent_mask,
                 chain_hidden: int = 64, chain_cov: str = "diag",
                 chain_rank: int = 4, chain_rnn_hidden: int = 64,
                 init_log_rate: float = 0.0, free_bits: float = 0.0, **common):
        super().__init__()
        hidden = common["hidden"]
        # Encoder feature: LTN's node log-odds (scale-FREE) plus log N, because
        # unlike LTN this model has to explain the total as well.
        self._init_pln(feature_dim=n_nodes + 1, **common)
        self.n_nodes = int(n_nodes)
        self.free_bits = float(free_bits)
        self.chain_cov = chain_cov
        self.register_buffer("left_mask", left_mask.float())
        self.register_buffer("parent_mask", parent_mask.float())

        levels = tree_levels(left_mask, parent_mask)
        self.n_chain_levels = levels["n_levels"]
        dims = levels["level_dim"]
        splits = levels["level_split"]
        self.level_dim = list(dims)
        self.split_dim = [int(idx.numel()) for idx in splits]
        for l, (mask, idx) in enumerate(zip(levels["level_mask"], splits)):
            # Derived from the bundle's masks, like batch_taxon_present: never
            # read from a checkpoint, always rebuilt from the tree.
            self.register_buffer(f"level_mask_{l}", mask, persistent=False)
            self.register_buffer(f"level_split_{l}", idx, persistent=False)
        n_trans = self.n_chain_levels - 1

        # ── generative: p(Z^1 | z) and the transitions p(Z^{l+1} | Z^l, z) ────
        # Both condition on h_dec = dec(z), the COVARIATE-FREE decoder trunk, so
        # the batch reaches the composition only through the u->z residual.
        self.root_prior = _ChainGaussian(hidden, 1, chain_hidden, cov="diag",
                                         init_mean_bias=float(init_log_rate))
        self.trans = nn.ModuleList([
            _ChainGaussian(dims[l] + hidden, self.split_dim[l], chain_hidden,
                           cov=chain_cov, rank=chain_rank)
            for l in range(n_trans)])

        # ── inference: the paper's residual amortized backward posterior ──────
        # e^l embeds level l's own observed counts; the forward GRU turns those
        # into E^l = a summary of X^{1:l}; each factor then reads the DEEPER
        # layer's latent plus (E^l, e^l), and they are sampled deepest-first.
        # Each factor also reads the ENCODER hidden state h -- the one thing
        # here the paper's posterior has no counterpart for, because it has no
        # latent above the chain. q stays a function of the DATA (h is
        # q(u|x,s)'s own hidden state, not a function of the sampled z), so the
        # bound stays valid; without it q could not see the batch the prior's
        # mean is conditioned on through z, which is the same reason
        # TreeRatioVAE amortizes its psi residual off h.
        self.obs_emb = nn.ModuleList([nn.Linear(dims[l], chain_rnn_hidden)
                                      for l in range(self.n_chain_levels)])
        self.rnn = nn.GRU(chain_rnn_hidden, chain_rnn_hidden, batch_first=True)
        self.post = nn.ModuleList([
            _ChainGaussian(self.split_dim[l + 1] + 2 * chain_rnn_hidden + hidden,
                           self.split_dim[l], chain_hidden,
                           cov=chain_cov, rank=chain_rank)
            for l in range(n_trans)])
        self.root_post = _ChainGaussian(
            self.split_dim[0] + 2 * chain_rnn_hidden + hidden, 1, chain_hidden,
            cov="diag", init_mean_bias=float(init_log_rate))

    # ── tree bookkeeping ─────────────────────────────────────────────────────
    def _feature(self, counts):
        psi_hat = empirical_psi(counts, self.left_mask, self.parent_mask)
        return torch.cat([psi_hat, torch.log1p(counts.sum(-1, keepdim=True))], -1)

    @staticmethod
    def _child_state(psi):
        """A split's children coordinates, ``[psi/2, -psi/2]`` per parent.

        This is the paper's projection ``P^l`` for a binary sibling group, so
        the state handed to the next transition is already identifiable: the
        constant offset softmax cannot see is never represented at all.
        """
        return torch.stack([0.5 * psi, -0.5 * psi], dim=-1).reshape(psi.shape[0], -1)

    def _psi_full(self, psis):
        """Scatter the per-level splits into one ``(B, n_nodes)`` psi vector.

        Every interior node is emitted by exactly one level (asserted in
        ``tests/test_pln.py``), so this is a permutation, not a reduction.
        """
        out = psis[0].new_zeros(psis[0].shape[0], self.n_nodes)
        for l, psi in enumerate(psis):
            out = out.index_copy(1, getattr(self, f"level_split_{l}"), psi)
        return out

    # ── the chain ────────────────────────────────────────────────────────────
    def _observations(self, counts):
        """(per-level embeddings e^l, forward summaries E^l of X^{1:l})."""
        embs = []
        for l in range(self.n_chain_levels):
            y = counts @ getattr(self, f"level_mask_{l}").t()
            embs.append(F.relu(self.obs_emb[l](torch.log1p(y))))
        seq = torch.stack(embs, dim=1)                      # (B, L, H)
        summaries, _ = self.rnn(seq)                        # (B, L, H)
        return embs, summaries

    def _posterior_chain(self, counts, h_enc, sample: bool = True):
        """Sample the whole chain backward under q, deepest layer first.

        Returns ``(psis, z1, log_q)``: the per-level splits, the root log-rate,
        and ``log q(Z | X)`` at the drawn value (per row).  ``sample=False``
        takes each factor's mean instead, for a deterministic reconstruction.
        """
        embs, summaries = self._observations(counts)
        n_trans = len(self.trans)
        psis = [None] * n_trans
        log_q = counts.new_zeros(counts.shape[0])
        deeper = counts.new_zeros(counts.shape[0], 0)
        for l in range(n_trans - 1, -1, -1):
            ctx = torch.cat([deeper, summaries[:, l + 1], embs[l + 1], h_enc], dim=-1)
            q = self.post[l].dist(ctx)
            psi = q.rsample() if sample else q.mean
            log_q = log_q + q.log_prob(psi)
            psis[l] = psi
            deeper = psi
        ctx0 = torch.cat([deeper, summaries[:, 0], embs[0], h_enc], dim=-1)
        q0 = self.root_post.dist(ctx0)
        z1 = q0.rsample() if sample else q0.mean
        log_q = log_q + q0.log_prob(z1)
        return psis, z1, log_q

    def _prior_log_prob(self, h_dec, psis, z1):
        """``log p(Z | z)`` at a given chain value, evaluated FORWARD."""
        log_p = self.root_prior.dist(h_dec).log_prob(z1)
        state = z1
        for l, psi in enumerate(psis):
            log_p = log_p + self.trans[l].dist(
                torch.cat([state, h_dec], dim=-1)).log_prob(psi)
            state = self._child_state(psi)
        return log_p

    def _prior_chain(self, h_dec, sample: bool = True):
        """Draw a chain from the generative model: root log-rate, then splits."""
        p0 = self.root_prior.dist(h_dec)
        z1 = p0.sample() if sample else p0.mean
        state, psis = z1, []
        for l in range(len(self.trans)):
            p = self.trans[l].dist(torch.cat([state, h_dec], dim=-1))
            psi = p.sample() if sample else p.mean
            psis.append(psi)
            state = self._child_state(psi)
        return psis, z1

    def decode(self, z, s=None, eps=None, return_hidden=False):
        """One prior draw of the chain, as ``(psi, gate_logits)``.

        Interface-compatible with ``TreeRatioVAE.decode`` (whose callers expect
        the realized node log-odds), but note this family's decode is a DRAW,
        never a point: psi is generated by the chain, not by a head.
        """
        h_dec = self.dec(z)
        psis, _z1 = self._prior_chain(h_dec)
        psi = self._psi_full(psis)
        return (psi, None, h_dec) if return_hidden else (psi, None)

    # ── objective ────────────────────────────────────────────────────────────
    def elbo(self, counts, s=None, beta: float = 1.0, n_train: int = None, subj=None):
        h = self._enc_hidden(counts, s)
        mu, logvar, u_factor = self._posterior(h)
        u, recon_w = moe_shared_u(self, mu, logvar, subj, factor=u_factor)
        z, kl_z, zu_penalty, eps_vec = uz_z_and_penalty(self.uz, self.pz_scale, u, s)
        z, kl_batch_re, batch_re_sqnorm = self._apply_latent_batch_re(
            z, u, s, h=h, posterior=True, sample=True)
        z, kl_subj_raw = add_subject_re(self, z, subj)

        psis, z1, log_q = self._posterior_chain(counts, h)
        h_dec = self.dec(z)
        log_p = self._prior_log_prob(h_dec, psis, z1)
        psi = self._psi_full(psis)

        # The observation model, exactly as the paper writes it: a Poisson at
        # the root for the absolute total, then the multinomial (here binomial)
        # splits down the tree.
        n_obs = counts.sum(-1)
        log_lik = (ltn_log_likelihood(counts, psi, self.left_mask, self.parent_mask)
                   + poisson_log_prob(n_obs, z1.squeeze(-1)))
        recon_abund = w_mean(-log_lik, recon_w)

        # The chain's latent term. Single-sample estimate rather than a
        # layer-wise analytic KL: the forward prior and the backward posterior
        # factorise in OPPOSITE orders, so there is no matching pair of
        # Gaussians to hand to kl_divergence -- see the module docstring.
        kl_chain = w_mean(log_q - log_p, recon_w)

        kl_u = self._u_prior_kl(mu, logvar, u, u_factor, self.free_bits)
        kl_subj = amortise(kl_subj_raw, n_train, counts)
        sn_term, sn_ce, sn_acc = sn_head_loss(self, eps_vec, s)
        u_adv_term, u_adv_ce, u_adv_acc = u_adv_loss(self, u, s)
        with torch.no_grad():
            depth_nll = -poisson_log_prob(n_obs, z1.squeeze(-1)).mean()

        loss = assemble_loss(self, recon_abund, kl_u, kl_subj, kl_z, beta,
                             extra=kl_chain + kl_batch_re) + sn_term + u_adv_term
        zero = counts.new_zeros(())
        return loss, diag_dict(loss, recon_abund, zero, kl_u, kl_subj, kl_z,
                               zu_penalty, self.pz_scale, counts,
                               kl_eps=kl_chain, kl_batch_re=kl_batch_re,
                               batch_re_sqnorm=batch_re_sqnorm,
                               sn_ce=sn_ce, sn_acc=sn_acc,
                               u_adv_ce=u_adv_ce, u_adv_acc=u_adv_acc,
                               depth_nll=depth_nll.double())

    def forward(self, counts, s=None, beta: float = 1.0, n_train: int = None, subj=None):
        return self.elbo(counts, s, beta, n_train, subj)

    # ── generation / reconstruction ──────────────────────────────────────────
    def _gated_props(self, z, s, apply_gate, chain=None):
        """Proportions from one chain draw, plus the N drawn at its root.

        ``chain`` overrides the prior draw with an already-sampled
        ``(psis, z1)`` -- how ``reconstruct`` feeds in the posterior chain.
        ``apply_gate`` is accepted and ignored (this family has no gate).
        """
        h_dec = self.dec(z)
        psis, z1 = chain if chain is not None else self._prior_chain(h_dec)
        self._pending_depth = self._draw_total(z1.squeeze(-1))
        return tree_ratio_to_proportions(self._psi_full(psis), self.left_mask,
                                         self.parent_mask)

    @torch.no_grad()
    def reconstruct(self, counts, s=None, cov_free=True, apply_gate=True,
                    return_counts=False, depth=None, chain_noise=True, **_ignored):
        """Reconstruct from the POSTERIOR chain q(Z|X), never the prior.

        ``chain_noise=False`` uses each backward factor's mean instead of a
        draw, giving the deterministic reconstruction.
        """
        h = self._enc_hidden(counts, s)
        u = self._posterior_mean(h)
        z = u if cov_free else self._apply_uz(u, s, h=h, posterior=True)
        psis, z1, _ = self._posterior_chain(counts, h, sample=chain_noise)
        props = self._gated_props(z, s, apply_gate, chain=(psis, z1))
        props = self._tail(props)
        if return_counts:
            d = depth if depth is not None else self._resolve_depth(counts=counts)
            return props, emit_counts(self, props, d)
        return props

    @torch.no_grad()
    def reconstruct_predictive(self, counts, s=None, n_rep=100, cov_free=False,
                               apply_gate=True, depth=None, **_ignored):
        """Posterior-predictive replicates: ``n_rep`` fresh draws of BOTH u and
        the chain, per sample.

        Overridden because the inherited implementation looks for a residual
        module (``psi_residual``/``logit_residual``) to draw from its posterior
        and, finding none here, would fall back to ``_gated_props``'s PRIOR
        chain -- which is the right draw for generation and the wrong one for a
        posterior predictive check.
        """
        h = self._enc_hidden(counts, s)
        mu, logvar = self.enc_mu(h), self.enc_logvar(h).clamp_min(self.u_min_logvar)
        n = counts.shape[0]
        s_r = s.repeat(n_rep) if s is not None else None
        u = self.reparam(mu.repeat(n_rep, 1), logvar.repeat(n_rep, 1))
        z = u if cov_free else self._apply_uz(u, s_r, h=h.repeat(n_rep, 1),
                                              posterior=True, sample=True)
        counts_r = counts.repeat(n_rep, 1)
        psis, z1, _ = self._posterior_chain(counts_r, h.repeat(n_rep, 1))
        props = self._gated_props(z, s_r, apply_gate, chain=(psis, z1))
        props = self._tail(props)
        # Through _resolve_depth, not counts_r.sum() directly: it returns the
        # same observed depths AND consumes the draw _gated_props just stashed,
        # so no stale depth can survive this call.
        d = depth if depth is not None else self._resolve_depth(counts=counts_r)
        return emit_counts(self, props, d).view(n_rep, n, -1)


#: Back-compat aliases. The names ``FlatPLNVAE``/``TreePLNVAE`` referred to the
#: Poisson-root LN/LTN models that are now ``poisson_depth=True`` on FlatVAE /
#: TreeRatioVAE, so they are deliberately NOT re-pointed at the classes above --
#: anything importing them should say which of the two models it means.
_PoissonTotal = PoissonTotal          # moved to depth.py on 2026-09-08

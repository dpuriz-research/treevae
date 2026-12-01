"""
treevae/ltn_cov.py — LTNCovVAE: the tree-ratio Binomial cascade with an EXPLICIT
node-space Gaussian residual, in two covariance parameterizations that bracket
the LTN paper's central claim.

Wang, Mao & Ma (arXiv 2106.15051) argue that what separates LTN from DTM is the
cross-node covariance of the log-odds: DTM spends only K-1 scalars on a
(K-1)x(K-1) covariance and therefore "still assumes mutual independence among
theta(A)'s" (sec 2.2), while LTN puts a full MVN on psi and can be endowed with a
sparsity- or low-rank-regularized Sigma (sec 3.1, the gLasso prior on Omega).
This module implements BOTH ends of that argument on identical machinery, so the
only thing that differs between the two runs is the covariance:

    psi_i = mu_psi(z_i) + eps_i          mu_psi = TreeRatioVAE's decoder
    x_i | psi_i = product of Binomial splits down the tree

  psi_cov="diag"    eps ~ N(0, diag(d))       the LIGHT model: independent splits.
                    K-1 free scalars, exactly DTM's covariance budget but with a
                    Gaussian instead of a Beta at each node.

  psi_cov="glasso"  eps ~ N(0, Omega^-1), Omega = A A^T (A lower-triangular),
                    plus the paper's graphical-lasso prior on the PRECISION added
                    to the objective as an L1 shrinkage term (see
                    ``GLassoNodeCov.penalty``).  The HEAVY model: a full
                    (K-1)x(K-1) covariance, kept identifiable by shrinking Omega
                    toward a sparse structure.

The two nest exactly: forcing A's strictly-lower triangle to zero makes the
glasso variant equal the diagonal one node-for-node (asserted in
tests/test_likelihoods.py), so an h^2 gap between them is attributable to
cross-node correlation and nothing else.

Deviations from the paper, both deliberate:
  * Inference is VARIATIONAL, not blocked Polya-Gamma Gibbs. The gLasso prior therefore enters as a
    differentiable MAP penalty on Omega rather than through Wang (2012)'s block
    Gibbs update, so "glasso" here means the L1 shrinkage, not the exact
    posterior.
  * The mean model is the project's neural decoder with the MrVI u->z batch
    residual, not the paper's linear ``alpha*s + beta^T z``.

NO *LEARNED* ZERO-INFLATION GATE, by construction.  The paper's own position is
that an explicit zero-inflation component "can distort the identifiability and
interpretability of the actual meaning of the non-zero component" (sec 2.4), and
that adequately modelling cross-sample variation in psi generates the right
proportion of zeros on its own.  Testing that claim is the point of this model,
so the constructor refuses a learned per-sample gate rather than letting one mask
the result.

The one admitted exception is ``zi_mode="batch_wide"``: the deterministic
(n_batches, K) table of which taxa a batch ever observed, applied to p AFTER
sampling and then renormalised.  That is a data fact about the batch rather than
extra generative capacity — no parameters, no draw — and it never enters the
likelihood (``elbo`` builds no gate term), so it changes what is generated
without changing what was fitted.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    MIN_LOG_D,
    FlatVAE,
    TreeRatioVAE,
    _apply_zi_mask,
    _fixed_gate_logits,
    _zi_gate_mask,
    zi_recon_term,
    add_subject_re,
    amortise,
    assemble_loss,
    depth_loss,
    diag_dict,
    kl_u_gaussian,
    moe_shared_u,
    sn_head_loss,
    u_adv_loss,
    uz_z_and_penalty,
    w_mean,
)
from .tree import ltn_log_likelihood, sample_counts, tree_ratio_to_proportions
from .model import emit_counts

#: The covariance family now LIVES IN model.py, so TreeRatioVAE can offer it off
#: a config key (`psi_cov`) rather than requiring this separate class. Re-exported
#: here because the classes were introduced in this module and the tests, the
#: LNCovVAE below and existing checkpoints all reference them by this path.
from .model import (  # noqa: E402,F401
    CHOL_DIAG_FLOOR, PSI_COV_MODES, DiagNodeCov, GLassoNodeCov,
    _NodeResidualBase, make_node_cov,
)


class LTNCovVAE(TreeRatioVAE):
    """Tree-ratio Binomial cascade + an explicit node-space Gaussian residual.

    Everything except the residual and the likelihood is inherited unchanged from
    ``TreeRatioVAE``: the FiLM-conditioned encoder, the MrVI u->z cross-attention
    batch residual, the covariate-free decoder, VAMP generation.  So this differs
    from the GOLD ``ltn`` cell in exactly two ways — the zero-inflation gate is
    gone, and psi carries a structured residual — which is what makes the h^2
    comparison interpretable.

    ``psi_cov``: "diag" (independent splits) or "glasso" (full precision with the
    paper's L1 shrinkage).  ``glasso_lambda`` is inert under "diag".
    """

    def __init__(self, *args, psi_cov: str = "diag", glasso_lambda: float = 10.0,
                 psi_noise_rank: int = 8, **kwargs):
        # ``psi_noise_rank`` is consumed HERE, not forwarded: it sizes this
        # class's own psi_cov residual under psi_cov="lowrank".  TreeRatioVAE's
        # identically-named argument sizes the residual this class pins OFF
        # (psi_explicit_effects=False below), so forwarding it would only ever
        # configure a module that does not exist.
        # No LEARNED gate, ever: a per-sample pi(s) would be a different model
        # and would mask the sec-2.4 question this class exists to ask. But
        # zi_mode="batch_wide" is not a learned component -- it is a
        # deterministic (n_batches, K) statement of which taxa a batch ever
        # observed, applied to p AFTER sampling and then renormalised. That is a
        # data fact about the batch, not extra generative capacity, so it is
        # allowed as a data-derived generation mask.
        # Every zi_mode is accepted. The DEFAULT is gate-free, which is the
        # configuration the sec-2.4 question has to be asked in (does the psi
        # covariance alone reproduce real sparsity?), and gen_configs only turns
        # a gate on when a sweep passes an explicit keep_gate. But the follow-up
        # question -- does covariance ADD anything on top of a gate? -- needs the
        # gated cells, so refusing them outright just made the model unable to
        # answer it. Read any gated ltn_cov cell against gated LTN, not against
        # the gate-free arms.
        if kwargs.get("psi_explicit_effects"):
            raise ValueError(
                "ltn_cov's own residual IS the explicit psi-space effect; "
                "psi_explicit_effects=True would add a second, double-counting "
                "residual. Use model='tree' for that variant.")
        # ...and the same holds for the INHERITED default, which TreeRatioVAE
        # flipped to True on 2026-08-31. self.psi_cov below is this class's
        # stochastic decoder; pin the parent's residual off explicitly so it
        # cannot arrive silently.
        kwargs["psi_explicit_effects"] = False
        if kwargs.get("branch_length_prior"):
            raise ValueError(
                "branch_length_prior is not implemented for ltn_cov (the diag "
                "and glasso priors are both learned unscaled); it would be a "
                "silent no-op.")
        super().__init__(*args, **kwargs)
        self.psi_cov_mode = psi_cov
        self.psi_cov = make_node_cov(psi_cov, self.n_nodes,
                                     hidden=self.enc_mu.in_features,
                                     glasso_lambda=glasso_lambda,
                                     rank=psi_noise_rank)

    def elbo(self, counts, s=None, beta: float = 1.0, n_train=None, subj=None):
        h = self._enc_hidden(counts, s)
        mu, logvar, u_factor = self._posterior(h)
        u, recon_w = moe_shared_u(self, mu, logvar, subj, factor=u_factor)
        z, kl_z, zu_penalty, eps_vec = uz_z_and_penalty(self.uz, self.pz_scale, u, s)
        z, kl_batch_re, batch_re_sqnorm = self._apply_latent_batch_re(
            z, u, s, h=h, posterior=True, sample=True)
        z, kl_subj_raw = add_subject_re(self, z, subj)
        psi_mean, gate_logits = self.decode(z, s)   # None unless a LEARNED gate

        eps_mu, eps_logvar = self.psi_cov.posterior(h)      # q(eps | x)
        psi = psi_mean + self.psi_cov.sample(eps_mu, eps_logvar)
        log_lik = ltn_log_likelihood(counts, psi, self.left_mask, self.parent_mask)
        recon_abund = w_mean(-log_lik, recon_w)
        kl_psi = self.psi_cov.kl(eps_mu, eps_logvar)

        # Zero-inflation mixture term, on the deterministic mean composition --
        # same convention as every other gated model here. Zero for the
        # gate-free default AND for zi_mode="batch_wide" (whose logits are None
        # both from decode and from _fixed_gate_logits), so the covariance-only
        # cells are bit-identical to before this branch existed.
        if gate_logits is None:
            gate_logits = _fixed_gate_logits(self, s)
        props = tree_ratio_to_proportions(psi_mean, self.left_mask, self.parent_mask)
        recon_pres = zi_recon_term(counts, props, gate_logits, recon_w)

        kl_u = self._u_prior_kl(mu, logvar, u, u_factor)
        kl_subj = amortise(kl_subj_raw, n_train, counts)
        sn_term, sn_ce, sn_acc = sn_head_loss(self, eps_vec, s)
        u_adv_term, u_adv_ce, u_adv_acc = u_adv_loss(self, u, s)
        depth_term, depth_nll, depth_recon, depth_kl, depth_sigma = depth_loss(
            self, counts, s, z=z, recon_w=recon_w)

        # The gLasso MAP term sits OUTSIDE beta: kl_warmup exists to stop the
        # latent collapsing early, and an L1 shrinkage on a global parameter has
        # no such failure mode — fading it in would just leave Omega unregularised
        # exactly while it is being fit.
        reg = amortise(self.psi_cov.penalty(), n_train, counts)
        loss = assemble_loss(self, recon_abund + recon_pres, kl_u, kl_subj,
                             kl_z, beta, extra=kl_batch_re) + beta * kl_psi + reg + sn_term + u_adv_term + depth_term
        # run_epoch's key set is fixed, so the residual KL and the gLasso penalty
        # share the "kl_eps" (psi residual) slot; reg is 0 under psi_cov="diag".
        return loss, diag_dict(loss, recon_abund, recon_pres, kl_u, kl_subj, kl_z,
                               zu_penalty, self.pz_scale, counts,
                               kl_eps=kl_psi + reg, kl_batch_re=kl_batch_re,
                               batch_re_sqnorm=batch_re_sqnorm,
                               sn_ce=sn_ce, sn_acc=sn_acc,
                               u_adv_ce=u_adv_ce, u_adv_acc=u_adv_acc,
                               depth_nll=depth_nll, depth_recon=depth_recon,
                               depth_kl=depth_kl, depth_sigma=depth_sigma)

    def _gated_props(self, z, s, apply_gate, eps=None):
        """``eps`` is the posterior residual when reconstructing; generation
        draws it from the prior so samples carry the same node-level covariance
        the likelihood was fit with.

        Under ``zero_inflated`` (only ever ``zi_mode="batch_wide"`` here, see
        __init__) the composition is masked to the taxa that batch ever observed
        and renormalised — a POST-HOC step on p, with the likelihood left
        gate-free either way (``elbo`` never builds a gate term, and
        ``_fixed_gate_logits`` returns None for batch_wide), so the mask changes
        what is generated without changing what was fitted."""
        psi_mean, _ = self.decode(z, s)
        if eps is None:
            eps = self.psi_cov.sample_prior(psi_mean.shape[0], psi_mean.device)
        props = tree_ratio_to_proportions(psi_mean + eps,
                                          self.left_mask, self.parent_mask)
        # Guarded on self.zero_inflated, not on zi_mode alone: _zi_gate_mask
        # reads zi_mode unconditionally, so an unguarded call would apply a mask
        # for a model whose config never asked for one.
        mask = (_zi_gate_mask(self, s, None, apply_gate)
                if self.zero_inflated else None)
        return _apply_zi_mask(props, mask)

    @torch.no_grad()
    def reconstruct(self, counts, s=None, cov_free=True, apply_gate=True,
                    return_counts=False, depth=None, psi_noise=True, **_ignored):
        h = self._enc_hidden(counts, s)
        u = self._posterior_mean(h)
        z = u if cov_free else self._apply_uz(u, s, h=h, posterior=True)
        # eps=None would mean "draw from the prior" to _gated_props, which is the
        # opposite of psi_noise=False, so the noise-free arm passes zeros.
        eps = (self.psi_cov.posterior(h)[0] if psi_noise
               else counts.new_zeros(counts.shape[0], self.n_nodes))
        props = self._gated_props(z, s, apply_gate, eps=eps)
        props = self._tail(props)
        if return_counts:
            d = depth if depth is not None else self._resolve_depth(counts=counts)
            return props, emit_counts(self, props, d)
        return props


class LNCovVAE(FlatVAE):
    """The TREE-FREE control for ``LTNCovVAE``: the identical covariance
    machinery on the flat softmax logits instead of the tree node log-odds.

        logits_i = dec(z_i) + eps_i,   eps_i ~ N(0, Sigma),   p_i = softmax(logits_i)
        x_i | p_i ~ Multinomial(N, p_i)

    Why it exists: LTN-Cov's gain over plain LTN could be the cross-node
    covariance, or it could be having ANY per-sample stochastic residual on the
    composition — and plain LN has neither, so LTN-Cov vs LN is a two-variable
    comparison. Giving LN the same diag/glasso residual makes the pair differ in
    exactly one thing, the TREE: LTN-Cov puts Sigma on the K-1 tree node
    log-odds, LN-Cov puts it on the K flat logits. Both use the same
    ``DiagNodeCov`` / ``GLassoNodeCov`` (they are dimension-agnostic; only the
    width differs), the same encoder, the same mhattn u->z batch residual and
    the same gate options.

    One structural asymmetry to keep in mind when reading the two against each
    other: softmax is invariant to adding a constant to every logit, so the
    all-ones direction of eps is not identifiable here and Sigma effectively has
    K-1 usable dimensions — the same count as the tree model's node space. The
    KL to a zero-mean prior is what keeps that direction from drifting; it is not
    a free parameter, but it is also not doing any modelling work.
    """

    def __init__(self, *args, psi_cov: str = "diag", glasso_lambda: float = 10.0,
                 psi_noise_rank: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.psi_cov_mode = psi_cov
        self.psi_cov = make_node_cov(psi_cov, self.K,
                                     hidden=self.enc_mu.in_features,
                                     glasso_lambda=glasso_lambda,
                                     rank=psi_noise_rank)

    def elbo(self, counts, s=None, beta: float = 1.0, n_train=None, subj=None):
        h = self._enc_hidden(counts, s)
        mu, logvar, u_factor = self._posterior(h)
        u, recon_w = moe_shared_u(self, mu, logvar, subj, factor=u_factor)
        z, kl_z, zu_penalty, eps_vec = uz_z_and_penalty(self.uz, self.pz_scale, u, s)
        z, kl_batch_re, batch_re_sqnorm = self._apply_latent_batch_re(
            z, u, s, h=h, posterior=True, sample=True)
        z, kl_subj_raw = add_subject_re(self, z, subj)
        logits, gate_logits = self.decode(z, s)

        eps_mu, eps_logvar = self.psi_cov.posterior(h)
        logits = logits + self.psi_cov.sample(eps_mu, eps_logvar)
        logp = F.log_softmax(logits, dim=-1)
        recon_abund = w_mean(-(counts * logp).sum(-1), recon_w)   # Multinomial NLL
        kl_psi = self.psi_cov.kl(eps_mu, eps_logvar)

        if gate_logits is None:
            gate_logits = _fixed_gate_logits(self, s)
        recon_pres = zi_recon_term(counts, logp.exp(), gate_logits, recon_w)

        kl_u = self._u_prior_kl(mu, logvar, u, u_factor)
        kl_subj = amortise(kl_subj_raw, n_train, counts)
        sn_term, sn_ce, sn_acc = sn_head_loss(self, eps_vec, s)
        u_adv_term, u_adv_ce, u_adv_acc = u_adv_loss(self, u, s)
        depth_term, depth_nll, depth_recon, depth_kl, depth_sigma = depth_loss(
            self, counts, s, z=z, recon_w=recon_w)
        reg = amortise(self.psi_cov.penalty(), n_train, counts)

        loss = assemble_loss(self, recon_abund + recon_pres, kl_u, kl_subj,
                             kl_z, beta, extra=kl_batch_re) + beta * kl_psi + reg + sn_term + u_adv_term + depth_term
        return loss, diag_dict(loss, recon_abund, recon_pres, kl_u, kl_subj, kl_z,
                               zu_penalty, self.pz_scale, counts,
                               kl_eps=kl_psi + reg, kl_batch_re=kl_batch_re,
                               batch_re_sqnorm=batch_re_sqnorm,
                               sn_ce=sn_ce, sn_acc=sn_acc,
                               u_adv_ce=u_adv_ce, u_adv_acc=u_adv_acc,
                               depth_nll=depth_nll, depth_recon=depth_recon,
                               depth_kl=depth_kl, depth_sigma=depth_sigma)

    def _gated_props(self, z, s, apply_gate, eps=None, **_kw):
        logits, gate_logits = self.decode(z, s)
        if eps is None:
            eps = self.psi_cov.sample_prior(logits.shape[0], logits.device)
        props = F.softmax(logits + eps, dim=-1)
        return _apply_zi_mask(props, _zi_gate_mask(self, s, gate_logits, apply_gate))

    @torch.no_grad()
    def reconstruct(self, counts, s=None, cov_free=True, apply_gate=True,
                    return_counts=False, depth=None, psi_noise=True, **_ignored):
        h = self._enc_hidden(counts, s)
        u = self._posterior_mean(h)
        z = u if cov_free else self._apply_uz(u, s, h=h, posterior=True)
        eps = (self.psi_cov.posterior(h)[0] if psi_noise
               else counts.new_zeros(counts.shape[0], self.K))
        props = self._gated_props(z, s, apply_gate, eps=eps)
        props = self._tail(props)
        if return_counts:
            d = depth if depth is not None else self._resolve_depth(counts=counts)
            return props, emit_counts(self, props, d)
        return props

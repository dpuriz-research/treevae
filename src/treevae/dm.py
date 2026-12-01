"""
treevae/dm.py — the neural Dirichlet-tree multinomial generator.

TreeDMVAE is the overdispersed counterpart to TreeRatioVAE and shares its VAE
scaffold (encoder feature, covariate conditioning, latent, optional gate, and
generation API):

  TreeDMVAE  — the DIRICHLET-TREE MULTINOMIAL (DTM).  Each
               interior node A carries a Beta(a_A, b_A); the left/right split is
               Beta-Binomial (overdispersed analog of TreeRatioVAE's per-node
               Binomial).  The product of node Betas down the tree is a
               Dirichlet-tree on the leaves (Dennis 1991; Wang & Zhao 2017), and
               marginalising the counts gives the Dirichlet-tree multinomial.
               Generation samples theta_A ~ Beta(a_A, b_A) then inverts the
               tree-ratio transform.

It also exposes ``FlatDMVAE`` (``model: 'dm_flat'``), the corresponding
tree-free Dirichlet--Multinomial control.  Both share the common VAE scaffold,
including the optional matched latent batch random effect.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    _zi_gate_mask,
    _fixed_gate_logits,
    _apply_zi_mask,
    TreeRatioVAE,
    FlatVAE,
    amortise,
    assemble_loss,
    depth_loss,
    diag_dict,
    moe_shared_u,
    w_mean,
    add_subject_re,
    uz_z_and_penalty,
    sn_head_loss,
    u_adv_loss,
    branch_scale_from,
    zi_recon_term,
    kl_u_gaussian,
    dirichlet_multinomial_log_prob,
)
from .tree import tree_ratio_to_proportions, betabinom_tree_loglik

# NOTE (relocation, see model.py's TreeRatioVAE psi_dist="dirichlet" /
# FlatVAE logit_dist="dirichlet" branches): ``betabinom_tree_loglik`` now
# lives in tree.py (it's a tree-composition helper, a direct sibling of
# ltn_log_likelihood/tree_ratio_to_proportions, same left_mask/parent_mask
# machinery) and ``dirichlet_multinomial_log_prob`` now lives in model.py
# (it's tree-agnostic and model.py is where FlatVAE's own "dirichlet" branch
# needs it). Both are re-exported here under their original names purely so
# nothing outside this module has to change its import path — TreeDMVAE and
# FlatDMVAE below are unaffected either way, since Python resolves the names
# through this module's own namespace regardless of which file defines them.

_EPS = 1e-4


class TreeDMVAE(TreeRatioVAE):
    """Dirichlet-tree multinomial (DTM) VAE — per-node Beta-Binomial.

    free_bits (nats, default 0 = off): a per-dimension floor on kl_u's
    contribution — KL(q(u_i)||N(0,1)) is clamped to >= free_bits per latent
    dimension before summing.  Needed because this model's Beta-Binomial
    overdispersion can explain most of the data's variability WITHOUT any
    per-sample z at all (confirmed by ablation: it collapses — kl_u -> 0,
    recon_abund frozen — even with the zero-inflation gate fully disabled and
    with a much longer kl_warmup).  A per-dimension floor makes collapsing a
    dimension to exactly 0 strictly non-beneficial without inflating dimensions
    that are already informative, unlike a slower/lower beta (which only delays
    the same collapse).
    """

    def __init__(self, *args, free_bits: float = 0.0,
                 gen_conc_floor: float = 0.0, **kwargs):
        # (Until 2026-09-12 this constructor REFUSED a non-standard u_prior, to
        # keep the matched DTM comparator on N(0, I) while the fitted prior was
        # an LTN-only ablation. Section 3.3.3 compares priors ACROSS likelihood
        # families, so refusing here would have meant DTM -- the best-scoring
        # family on every cohort -- could not appear in its own prior sweep. The
        # DEFAULT is still "standard", so no existing config or checkpoint moves;
        # only a config that names a prior explicitly gets one.)
        # THIS decoder's stochastic element is theta ~ Beta(a(z), b(z)) below,
        # so it must never inherit TreeRatioVAE's psi residual: the two are
        # both "the per-sample dispersion" and stacking them double-counts it.
        # TreeRatioVAE defaults psi_explicit_effects to True (its residual IS
        # its only source of per-sample noise), so this has to be forced off
        # here rather than left to the parent's default.
        if kwargs.get("psi_explicit_effects"):
            raise ValueError(
                "dm_tree's Beta draw IS its stochastic decoder; "
                "psi_explicit_effects=True would add a second, double-counting "
                "dispersion term. Use model='tree' for the psi-residual variant.")
        kwargs["psi_explicit_effects"] = False
        super().__init__(*args, **kwargs)
        hidden = self.dec_psi.in_features                  # decoder hidden width
        del self.dec_psi                                   # replace psi head with (a,b)
        self.dec_ab = nn.Linear(hidden, 2 * self.n_nodes)
        self.free_bits = free_bits
        # GENERATION-ONLY concentration floor. DEFAULT 0 = OFF, and OFF is correct
        # for normally-trained runs: a healthy checkpoint learns concentrations
        # that already generate realistic alpha diversity, and a floor only
        # OVERSHOOTS richness. Applied solely in _gated_props, NEVER in
        # decode()/elbo (the likelihood stays floor-free/faithful). It exists as
        # an eval-time rescue for a PATHOLOGICAL checkpoint whose concentrations
        # collapsed toward 0: there theta ~ Beta(a,b) with a,b -> 0 is U-shaped,
        # every split routes ~all mass one way, and the sample collapses onto a
        # single leaf (richness -> 1).
        self.gen_conc_floor = gen_conc_floor
        # branch-length-informed precision: a+b is this model's analog of
        # _PsiResidual's diag(Sigma) — higher a+b = tighter split, lower = more
        # dispersed. Scaling down on long-branch (deep divergence) nodes lets them
        # be more dispersed; short-branch nodes stay tighter.
        if self.branch_length_prior:
            self.register_buffer(
                "branch_scale",
                branch_scale_from(self.node_branch_length, power=self.branch_length_power),
                persistent=False)
        else:
            self.branch_scale = None

    def decode(self, z, s=None, eps=None):
        """Returns (a, b, gate_logits).  ``eps`` is accepted for interface parity
        with TreeRatioVAE (the DM head has no psi-space residual)."""
        h_dec = self.dec(z)
        if getattr(self, "no_decoder", False):
            # decoder-free (treevae.nodec): z is the per-node mean logit and
            # nu = exp(log_nu) the per-node concentration.
            mu = torch.sigmoid(z)
            nu = self.log_nu.clamp(max=20.0).exp()
            a, bb = mu * nu + _EPS, (1.0 - mu) * nu + _EPS
        else:
            ab = F.softplus(self.dec_ab(h_dec)) + _EPS
            a, bb = ab[..., :self.n_nodes], ab[..., self.n_nodes:]
        if self.branch_scale is not None:
            a, bb = a / self.branch_scale, bb / self.branch_scale
        return a, bb, self._gate_logits(s, h_dec)

    def elbo(self, counts, s=None, beta=1.0, n_train=None, subj=None):
        h = self._enc_hidden(counts, s)
        mu, logvar, u_factor = self._posterior(h)
        u, recon_w = moe_shared_u(self, mu, logvar, subj, factor=u_factor)
        z, kl_z, zu_penalty, eps_vec = uz_z_and_penalty(self.uz, self.pz_scale, u, s)
        z, kl_batch_re, batch_re_sqnorm = self._apply_latent_batch_re(
            z, u, s, h=h, posterior=True, sample=True)
        z, kl_subj_raw = add_subject_re(self, z, subj)
        a, bb, gate_logits = self.decode(z, s)

        log_lik     = betabinom_tree_loglik(counts, a, bb, self.left_mask, self.parent_mask)
        recon_abund = w_mean(-log_lik, recon_w)
        if gate_logits is None:
            gate_logits = _fixed_gate_logits(self, s)
        # zero-inflation mixture using the Beta's MEAN split fraction as the
        # deterministic proportion input — no new sampling noise.
        theta_mean = a / (a + bb)
        psi_mean   = torch.logit(theta_mean.clamp(1e-6, 1 - 1e-6))
        props      = tree_ratio_to_proportions(psi_mean, self.left_mask, self.parent_mask)
        recon_pres = zi_recon_term(counts, props, gate_logits, recon_w)

        kl_u = self._u_prior_kl(mu, logvar, u, u_factor, self.free_bits)
        kl_subj = amortise(kl_subj_raw, n_train, counts)
        sn_term, sn_ce, sn_acc = sn_head_loss(self, eps_vec, s)
        u_adv_term, u_adv_ce, u_adv_acc = u_adv_loss(self, u, s)
        depth_term, depth_nll, depth_recon, depth_kl, depth_sigma = depth_loss(
            self, counts, s, z=z, recon_w=recon_w)

        loss = assemble_loss(self, recon_abund + recon_pres, kl_u, kl_subj, kl_z,
                             beta, extra=kl_batch_re) + sn_term + u_adv_term + depth_term
        return loss, diag_dict(loss, recon_abund, recon_pres, kl_u, kl_subj, kl_z,
                               zu_penalty, self.pz_scale, counts,
                               kl_batch_re=kl_batch_re,
                               batch_re_sqnorm=batch_re_sqnorm,
                               sn_ce=sn_ce, sn_acc=sn_acc,
                               u_adv_ce=u_adv_ce, u_adv_acc=u_adv_acc,
                               depth_nll=depth_nll, depth_recon=depth_recon,
                               depth_kl=depth_kl, depth_sigma=depth_sigma)

    def _gated_props(self, z, s, apply_gate, eps=None):
        a, bb, gate_logits = self.decode(z, s)
        if self.gen_conc_floor:                                    # gen-only
            a, bb = a.clamp_min(self.gen_conc_floor), bb.clamp_min(self.gen_conc_floor)
        theta = torch.distributions.Beta(a, bb).sample()           # per-node split frac
        psi   = torch.logit(theta.clamp(1e-6, 1 - 1e-6))
        props = tree_ratio_to_proportions(psi, self.left_mask, self.parent_mask)
        return _apply_zi_mask(props, _zi_gate_mask(self, s, gate_logits, apply_gate))


class FlatDMVAE(FlatVAE):
    """Flat Dirichlet--Multinomial VAE (the tree-free DM control).

    The decoder emits per-taxon Dirichlet concentrations.  This is the same
    Gaussian VAE / batch-conditioning scaffold as LN, but samples a composition
    from a Dirichlet before counts, so it is the non-tree counterpart to DTM.
    """

    def __init__(self, *args, free_bits: float = 0.0,
                 gen_conc_floor: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = self.dec_logits.in_features
        del self.dec_logits
        self.dec_alpha = nn.Linear(hidden, self.K)
        self.free_bits = float(free_bits)
        self.gen_conc_floor = float(gen_conc_floor)

    def decode(self, z, s=None):
        h_dec = self.dec(z)
        if getattr(self, "no_decoder", False):
            # decoder-free (treevae.nodec): z is the log concentration.
            alpha = z.clamp(max=20.0).exp() + _EPS
        else:
            alpha = F.softplus(self.dec_alpha(h_dec)) + _EPS
        return alpha, self._gate_logits(s, h_dec)

    def elbo(self, counts, s=None, beta=1.0, n_train=None, subj=None):
        h = self._enc_hidden(counts, s)
        mu, logvar, u_factor = self._posterior(h)
        u, recon_w = moe_shared_u(self, mu, logvar, subj, factor=u_factor)
        z, kl_z, zu_penalty, eps_vec = uz_z_and_penalty(self.uz, self.pz_scale, u, s)
        z, kl_batch_re, batch_re_sqnorm = self._apply_latent_batch_re(
            z, u, s, h=h, posterior=True, sample=True)
        z, kl_subj_raw = add_subject_re(self, z, subj)
        alpha, gate_logits = self.decode(z, s)

        recon_abund = w_mean(-dirichlet_multinomial_log_prob(counts, alpha), recon_w)
        if gate_logits is None:
            gate_logits = _fixed_gate_logits(self, s)
        props = alpha / alpha.sum(-1, keepdim=True)
        recon_pres = zi_recon_term(counts, props, gate_logits, recon_w)

        kl_u = self._u_prior_kl(mu, logvar, u, u_factor, self.free_bits)
        kl_subj = amortise(kl_subj_raw, n_train, counts)
        sn_term, sn_ce, sn_acc = sn_head_loss(self, eps_vec, s)
        u_adv_term, u_adv_ce, u_adv_acc = u_adv_loss(self, u, s)
        depth_term, depth_nll, depth_recon, depth_kl, depth_sigma = depth_loss(
            self, counts, s, z=z, recon_w=recon_w)
        loss = assemble_loss(self, recon_abund + recon_pres, kl_u, kl_subj, kl_z,
                             beta, extra=kl_batch_re) + sn_term + u_adv_term + depth_term
        return loss, diag_dict(loss, recon_abund, recon_pres, kl_u, kl_subj, kl_z,
                               zu_penalty, self.pz_scale, counts,
                               kl_batch_re=kl_batch_re,
                               batch_re_sqnorm=batch_re_sqnorm,
                               sn_ce=sn_ce, sn_acc=sn_acc,
                               u_adv_ce=u_adv_ce, u_adv_acc=u_adv_acc,
                               depth_nll=depth_nll, depth_recon=depth_recon,
                               depth_kl=depth_kl, depth_sigma=depth_sigma)

    def _gated_props(self, z, s, apply_gate, **_kw):
        alpha, gate_logits = self.decode(z, s)
        if self.gen_conc_floor:
            alpha = alpha.clamp_min(self.gen_conc_floor)
        props = torch.distributions.Dirichlet(alpha).sample()
        return _apply_zi_mask(props, _zi_gate_mask(self, s, gate_logits, apply_gate))

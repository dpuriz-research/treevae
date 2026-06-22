"""
treevae/dm.py — Dirichlet-Multinomial generators, with and without the tree.

Two overdispersed (Dirichlet-Multinomial) counterparts to the main models, sharing
the exact same VAE scaffold (encoder feature, FiLM batch conditioning, latent,
prevalence hurdle gate, VAMP generation) so they slot into every eval script:

  FlatDMVAE  — "DM without tree": flat Dirichlet-Multinomial head.  Decoder emits a
               per-taxon concentration α∈R^K_+; likelihood = DM(counts | α); a draw
               p ~ Dirichlet(α) gives the composition.  (Overdispersed analog of
               FlatVAE's Multinomial/softmax head.)

  TreeDMVAE  — "DM with tree": Dirichlet-tree-multinomial.  Each interior node A
               carries a Beta(a_A, b_A); the left/right split is Beta-Binomial
               (overdispersed analog of TreeRatioVAE's per-node Binomial).  The
               product of node Betas down the tree is a Dirichlet-tree on the
               leaves.  Generation samples θ_A ~ Beta(a_A, b_A) then inverts the
               tree-ratio transform.

Both subclass the corresponding main model and override only the likelihood head,
the ELBO abundance term, and the composition draw — everything else is inherited.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from components import dirichlet_multinomial_log_prob
from .model import TreeRatioVAE, FlatVAE
from .tree import tree_ratio_to_proportions

_EPS = 1e-4


def betabinom_tree_loglik(x_abs, a, b, left_mask, parent_mask):
    """Dirichlet-tree-multinomial log-likelihood: Σ_A Beta-Binomial(y_left|y_parent).

    Drops the per-node binomial coefficient (constant w.r.t. a,b), matching the
    convention of ``ltn_log_likelihood``.  Silent nodes (y_parent=0) contribute 0.
    """
    y_left   = x_abs @ left_mask.t()
    y_parent = x_abs @ parent_mask.t()
    y_right  = y_parent - y_left
    term = (torch.lgamma(y_left + a) + torch.lgamma(y_right + b)
            - torch.lgamma(y_parent + a + b)
            + torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b))
    active = (y_parent > 0).float()
    return (term * active).sum(dim=-1)


class TreeDMVAE(TreeRatioVAE):
    """Dirichlet-tree-multinomial VAE (per-node Beta-Binomial; 'DM with tree')."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = self.dec_psi.in_features                  # decoder hidden width
        del self.dec_psi                                   # replace ψ head with (a,b)
        self.dec_ab = nn.Linear(hidden, 2 * self.n_nodes)

    def decode(self, z, b, re_mode="sample"):
        c = self._batch_cond(b, re_mode)
        ab = F.softplus(self.dec_ab(self.dec(z, c))) + _EPS
        a, bb = ab[..., :self.n_nodes], ab[..., self.n_nodes:]
        return a, bb, self.gate(c)

    def elbo(self, counts, b, s=None, beta=1.0, n_train=None):
        mu, logvar = self.encode(counts, b)
        u = self.reparam(mu, logvar)
        z = self._apply_uz(u, s)
        a, bb, gate_logits = self.decode(z, b, re_mode="sample")

        log_lik     = betabinom_tree_loglik(counts, a, bb, self.left_mask, self.parent_mask)
        recon_abund = -log_lik.mean()
        presence    = (counts > 0).float()
        recon_pres  = F.binary_cross_entropy_with_logits(
            gate_logits, presence, reduction="none").sum(dim=-1).mean()
        recon = recon_abund + recon_pres

        kl_u = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
        if self.batch_mode == "random_effect":
            denom = float(n_train) if n_train else float(counts.shape[0])
            kl_re = self.re.kl_total() / denom
        else:
            kl_re = torch.zeros((), device=counts.device)

        loss = recon + beta * (kl_u + kl_re)
        return loss, {"loss": loss.detach(), "recon": recon.detach(),
                      "recon_abund": recon_abund.detach(), "recon_pres": recon_pres.detach(),
                      "kl": kl_u.detach(), "kl_re": kl_re.detach()}

    def _gated_props(self, z, b, re_mode, apply_gate):
        a, bb, gate_logits = self.decode(z, b, re_mode=re_mode)
        theta = torch.distributions.Beta(a, bb).sample()           # per-node split frac
        psi   = torch.logit(theta.clamp(1e-6, 1 - 1e-6))
        props = tree_ratio_to_proportions(psi, self.left_mask, self.parent_mask)
        if apply_gate:
            mask   = torch.bernoulli(torch.sigmoid(gate_logits))
            masked = props * mask
            empty  = masked.sum(-1, keepdim=True) == 0
            masked = torch.where(empty, props, masked)
            props  = masked / masked.sum(-1, keepdim=True)
        return props


class FlatDMVAE(FlatVAE):
    """Flat Dirichlet-Multinomial VAE (no tree; 'DM without tree')."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = self.dec_logits.in_features
        del self.dec_logits                                # replace softmax head with α
        self.dec_alpha = nn.Linear(hidden, self.K)

    def decode(self, z, b, re_mode="sample"):
        c = self._batch_cond(b, re_mode)
        alpha = F.softplus(self.dec_alpha(self.dec(z, c))) + _EPS
        return alpha, self.gate(c)

    def elbo(self, counts, b, s=None, beta=1.0, n_train=None):
        mu, logvar = self.encode(counts, b)
        u = self.reparam(mu, logvar)
        z = self._apply_uz(u, s)
        alpha, gate_logits = self.decode(z, b, re_mode="sample")

        recon_abund = -dirichlet_multinomial_log_prob(counts, alpha).mean()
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

        loss = recon + beta * (kl_u + kl_re)
        return loss, {"loss": loss.detach(), "recon": recon.detach(),
                      "recon_abund": recon_abund.detach(), "recon_pres": recon_pres.detach(),
                      "kl": kl_u.detach(), "kl_re": kl_re.detach()}

    def _gated_props(self, z, b, re_mode, apply_gate):
        alpha, gate_logits = self.decode(z, b, re_mode=re_mode)
        props = torch.distributions.Dirichlet(alpha).sample()
        if apply_gate:
            mask   = torch.bernoulli(torch.sigmoid(gate_logits))
            masked = props * mask
            empty  = masked.sum(-1, keepdim=True) == 0
            masked = torch.where(empty, props, masked)
            props  = masked / masked.sum(-1, keepdim=True)
        return props

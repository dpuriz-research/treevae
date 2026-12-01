"""VampPrior variants for Gaussian and Dirichlet ``u`` latents.

WHY THIS EXISTS
---------------
Every model in this package trains ``u`` against a FIXED ``N(0, I)`` prior
(``model.kl_u_gaussian``), and ``generate(mode="prior")`` draws from that same
``N(0, I)``.  On the small cohorts the aggregate posterior drifts a long way from
it — the reconstruction term is ~1e5 nats against a ``kl_u`` of ~50, so the KL is
0.04% of the objective and nothing holds ``q(u)`` in place.  Prior draws then land
where the decoder was never trained.  Measured on a K=13 single-study cohort:
h^2 0.100 sampling the prior vs 0.014 sampling the aggregate posterior, a 7x hole.

NOTE the repo's existing ``mode="vamp"`` is VAMP *generation* — it encodes real
reference samples at inference time.  It changes what is SAMPLED, not what is
FITTED, which is why ``score_one.py`` calls it "NOT a test of generative
validity".  This module is the other thing: a learned mixture-of-posteriors prior
that enters the ELBO, so the decoder is fitted against the prior it will be
sampled from.

    p(u) = (1/K) sum_k q(u | pseudo_k)

WHERE IT DOES AND DOES NOT HELP
-------------------------------
The hole is a symptom of the likelihood being too sharp, not a cause.  Give the
likelihood its own dispersion (``fixes.LTNOverdispersed``'s per-node Beta
concentration, or the DM/DTM family) and ``q(u)``'s posterior sd recovers from
~0.015 to ~0.3-0.6 on its own.  On combined4 there is NO hole to close at all
(prior 0.251 vs aggregate posterior 0.263).  So reach for this on small cohorts,
and after the likelihood is right — not instead of it.

USAGE
-----
    from treevae.vamp_prior import with_vamp_prior
    from treevae.tree import empirical_psi

    VampLTN = with_vamp_prior(TreeRatioVAE)
    feats   = empirical_psi(counts, left_mask, parent_mask)   # encoder features
    model   = VampLTN(..., n_pseudo=100, pseudo_init=feats)

Both variants compose with any ``_CovVAEBase`` subclass, including ones that
already override ``elbo``, and are available through ``loader.build_vae`` as
``u_prior="vamp"`` and ``u_prior="vamp_dirichlet"``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .model import emit_counts, gen_subject_re, kl_u_gaussian

__all__ = ["VampPrior", "DirichletVampPrior", "with_vamp_prior",
           "with_dirichlet_vamp_prior"]


class VampPrior(nn.Module):
    """K learnable pseudo-inputs in ENCODER-FEATURE space, pushed through the
    model's own encoder to give the prior's mixture components.

    The features are whatever ``model._feature`` produces — the smoothed node
    log-odds psi-hat for the tree models, CLR for the flat ones — so
    ``pseudo_init`` should be real rows of that, not noise.  Both are
    real-valued and unconstrained, so the pseudo-inputs need no reparameterization.

    ``pseudo_cov`` decides what covariate level the pseudo-inputs are encoded at,
    which matters because the encoder is FiLM-conditioned on s:

      "marginal" (default)
          Average the encoder hidden state over ALL covariate levels, so p(u) is
          batch-free BY CONSTRUCTION — matching what u is contractually supposed
          to be (the decoder never sees s; only the u->z residual does).  Costs
          ``n_levels`` passes over K rows, which is negligible next to the count
          likelihood.
      "ref"
          Encode at level 0.  Cheaper, but biases the prior toward whichever
          study happens to be index 0.  Offered for ablation, not recommended.

    Either way, re-run the batch-from-u probe after training: a mixture prior has
    enough capacity to start carrying study identity in its component
    assignments, which would defeat the point of the u/z split.
    """

    def __init__(self, pseudo_init: torch.Tensor, pseudo_cov: str = "marginal"):
        super().__init__()
        if pseudo_cov not in ("marginal", "ref"):
            raise ValueError(f"pseudo_cov must be marginal|ref, got {pseudo_cov!r}")
        if pseudo_init.ndim != 2:
            raise ValueError("pseudo_init must be (n_pseudo, feature_dim)")
        self.pseudo = nn.Parameter(pseudo_init.clone().float())
        self.pseudo_cov = pseudo_cov

    @property
    def n_pseudo(self) -> int:
        return self.pseudo.shape[0]

    def hidden(self, model):
        """Encoder hidden state for every learned pseudo-input."""
        x = self.pseudo
        if model.enc_cond == "none":
            h = model.enc(x)
        elif self.pseudo_cov == "ref":
            s0 = torch.zeros(len(x), dtype=torch.long, device=x.device)
            h = model.enc(x, s0)
        else:
            # One vectorised encoder call instead of n_levels serial calls.
            # HMC has hundreds of study levels, so the serial form made a
            # 100-pseudo-input prior hundreds of Python/module passes per
            # minibatch even though the mathematical operation is one batch.
            n = len(x)
            x_all = x.repeat(model.n_levels, 1)
            levels = torch.arange(model.n_levels, device=x.device).repeat_interleave(n)
            h = model.enc(x_all, levels).reshape(model.n_levels, n, -1).mean(0)
        return h

    def components(self, model):
        """(K, L) mean and log-variance of q(u | pseudo_k)."""
        h = self.hidden(model)
        return model.enc_mu(h), model.enc_logvar(h).clamp_min(model.u_min_logvar)

    def log_prob(self, u, model):
        """log p(u) = logsumexp_k log N(u; mu_k, diag(var_k)) - log K."""
        mu_k, lv_k = self.components(model)                        # (K, L)
        d = u.unsqueeze(1) - mu_k.unsqueeze(0)                     # (B, K, L)
        lg = (-0.5 * (math.log(2 * math.pi) + lv_k.unsqueeze(0)
                      + d.pow(2) / lv_k.exp().unsqueeze(0))).sum(-1)
        return torch.logsumexp(lg, dim=1) - math.log(mu_k.shape[0])

    @torch.no_grad()
    def sample(self, n: int, model):
        """Draw n samples: pick a component uniformly, then draw from it."""
        mu_k, lv_k = self.components(model)
        idx = torch.randint(0, mu_k.shape[0], (n,), device=mu_k.device)
        m, lv = mu_k[idx], lv_k[idx]
        return m + torch.exp(0.5 * lv) * torch.randn_like(m)


class DirichletVampPrior(VampPrior):
    """Mixture of Dirichlet variational posteriors at learned pseudo-inputs.

        p(u) = 1/K sum_k Dir(u; alpha(pseudo_k))

    This is the simplex-valued analogue of :class:`VampPrior`.  It uses the
    same learned pseudo-inputs and batch-marginal encoder context, but each
    component is produced by ``DirichletLatent.alpha_head`` rather than by the
    Gaussian mean/log-variance heads.
    """

    def components(self, model):
        if getattr(model, "u_dirichlet", None) is None:
            raise ValueError("DirichletVampPrior needs a Dirichlet latent")
        return model.u_dirichlet.concentration(self.hidden(model))

    def log_prob(self, u, model):
        """log p(u) for a uniform mixture of Dirichlet components."""
        alpha_k = self.components(model)                         # (K, L)
        values = u.unsqueeze(1).expand(-1, alpha_k.shape[0], -1) # (B, K, L)
        lg = torch.distributions.Dirichlet(alpha_k).log_prob(values)
        return torch.logsumexp(lg, dim=1) - math.log(alpha_k.shape[0])

    @torch.no_grad()
    def sample(self, n: int, model):
        """Choose a pseudo-posterior uniformly and draw on the simplex."""
        alpha_k = self.components(model)
        idx = torch.randint(0, alpha_k.shape[0], (n,), device=alpha_k.device)
        return torch.distributions.Dirichlet(alpha_k[idx]).sample()


def with_vamp_prior(base_cls):
    """Class factory: ``base_cls`` with its N(0, I) u-prior swapped for a VampPrior.

    Implemented as a DELTA on the parent objective rather than a reimplementation
    of it, using the identity

        loss_vamp = loss_parent + beta * (kl_vamp - kl_gauss)

    which is exact because the parent's loss is ``recon + beta*(kl_gauss +
    kl_subj [+ extra])`` and only the u-prior term differs.  That is what lets
    this compose with subclasses that already override ``elbo`` (for example
    TreeDMVAE) without touching them.

    Cost: one extra encoder pass per step, since the parent does not hand back
    the (mu, logvar) it drew.  kl_gauss is recomputed analytically from that
    second pass and is exact; kl_vamp is a single-sample MC estimate, unbiased
    under q whichever u is drawn.
    """

    class _Vamp(base_cls):
        def __init__(self, *args, n_pseudo: int = 100, pseudo_init=None,
                     pseudo_counts=None, pseudo_cov: str = "marginal", **kwargs):
            super().__init__(*args, **kwargs)
            if getattr(self, "u_dirichlet", None) is not None:
                # The delta identity above subtracts an analytic GAUSSIAN kl_u
                # and the pseudo-input components are Gaussian posteriors; under
                # a simplex latent neither term is the right object.
                raise ValueError(
                    "VampPrior cannot wrap a Dirichlet latent: its objective "
                    "subtracts the Gaussian u-KL and its components are "
                    "Gaussian posteriors.")
            if pseudo_init is None and pseudo_counts is not None:
                # Derive the features with the model's OWN _feature, rather than
                # letting each caller reimplement it. That method is
                # family-specific (empirical_psi over the tree masks for the tree
                # models, CLR for the flat ones) and depends only on buffers that
                # super().__init__ has already set, so it is safe to call here.
                # A caller computing CLR or psi-hat itself would eventually drift
                # from the encoder's actual input space, and the mixture would
                # then sit somewhere the encoder never maps real data to.
                with torch.no_grad():
                    pseudo_init = self._feature(pseudo_counts)
            if pseudo_init is None:
                raise ValueError(
                    "pseudo_init or pseudo_counts is required: real encoder "
                    "features (tree.empirical_psi for the tree models, CLR for "
                    "the flat ones), or the raw counts to derive them from. A "
                    "noise init gives the mixture no reason to sit where the "
                    "data does.")
            if getattr(self, "u_prior", None) is not None:
                raise ValueError(
                    "Choose one fitted u prior: u_prior='learned_gaussian' / "
                    "'learned_mog', or VampPrior. Combining their KL replacements "
                    "is not defined.")
            if pseudo_init.shape[0] < n_pseudo:
                raise ValueError(f"pseudo_init has {pseudo_init.shape[0]} rows, "
                                 f"need >= n_pseudo={n_pseudo}")
            if getattr(self, "free_bits", 0.0):
                # The per-dimension floor clamps KL(q_i || N(0,1)) dimension by
                # dimension. Under a mixture prior the KL does not factorise
                # over dimensions at all, so the clamp has no meaning here.
                raise ValueError(
                    "free_bits is undefined under a mixture prior (it clamps a "
                    "per-dimension KL against a factorised standard normal). "
                    "Set free_bits=0; the VampPrior addresses the same collapse "
                    "by other means.")
            self.vamp = VampPrior(pseudo_init[:n_pseudo], pseudo_cov)

        def elbo(self, counts, s=None, beta: float = 1.0, n_train: int = None,
                 subj=None):
            loss, diag = super().elbo(counts, s, beta, n_train, subj)
            h = self._enc_hidden(counts, s)
            mu = self.enc_mu(h)
            logvar = self.enc_logvar(h).clamp_min(self.u_min_logvar)
            kl_gauss = kl_u_gaussian(mu, logvar, 0.0)               # analytic
            u = self.reparam(mu, logvar)
            log_q = (-0.5 * (math.log(2 * math.pi) + logvar
                             + (u - mu).pow(2) / logvar.exp())).sum(-1)
            kl_vamp = (log_q - self.vamp.log_prob(u, self)).mean()  # MC, 1 sample
            diag = dict(diag)
            diag["kl"] = kl_vamp.detach()
            return loss + beta * (kl_vamp - kl_gauss), diag

        @torch.no_grad()
        def sample_u_prior(self, n: int, device=None):
            """Prior draw of u — from the mixture, not from N(0, I).

            OVERRIDES THE BASE-CLASS NAME ON PURPOSE. ``_CovVAEBase`` exposes
            this as ``sample_u_prior(n, device)`` and every caller in the repo
            uses that name (``model.generate``, the latent diagnostics). An
            earlier version of this class defined ``sample_u(n)`` instead, which
            nothing called: the mixture was therefore bypassed by every path
            except ``generate(mode="prior")`` below, silently handing back
            N(0, I) draws from the un-overridden parent.
            """
            return self.vamp.sample(n, self)

        @torch.no_grad()
        def generate(self, batch_id, n, mode="prior", vamp_counts=None,
                     vamp_s=None, return_counts=False,
                     depth=None, apply_gate=True, cov_free=False, **kw):
            """Prior draws come from the mixture; every other mode defers.

            ``vamp_counts``/``vamp_s`` MUST be declared here even though the
            prior branch ignores them. They are the reference rows for VAMP
            *generation* -- unrelated to VampPrior despite the name -- and
            ``score_one._generate_matched`` passes them on EVERY call, including
            mode="prior". The base ``generate`` declares them, so it absorbs
            them; this override did not, so they fell into ``**kw`` and were
            forwarded into ``_gated_props``, which has no such argument. That
            killed h^2 scoring for 11 of 13 vamp cells with
            "TreeRatioVAE._gated_props() got an unexpected keyword argument
            'vamp_counts'" -- and only after a full training sweep had run.
            """
            if mode != "prior":
                return super().generate(batch_id, n, mode=mode,
                                        vamp_counts=vamp_counts, vamp_s=vamp_s,
                                        return_counts=return_counts, depth=depth,
                                        apply_gate=apply_gate, cov_free=cov_free, **kw)
            from .tree import sample_counts
            device = self.enc_mu.weight.device
            s_tgt = torch.full((n,), int(batch_id), dtype=torch.long, device=device)
            u = self.vamp.sample(n, self)
            z = u if cov_free else self._apply_uz(u, s_tgt)
            # Every other _gated_props call site in the package passes the
            # result through _tail() (model.py x6, pln.py x3, ltn_cov.py x2).
            # Omitting it here made a vamp run silently generate at T=1 no
            # matter what set_tail_temperature() had been told -- and the tail
            # temperature is the only intervention measured to move LTN's
            # richness, so the omission would have muted the one axis that works.
            props = self._tail(self._gated_props(z, s_tgt, apply_gate, **kw))
            if return_counts:
                d = depth if depth is not None else self._resolve_depth(n=n, batch_id=batch_id)
                return props, emit_counts(self, props, d)
            return props

    _Vamp.__name__ = f"Vamp{base_cls.__name__}"
    _Vamp.__qualname__ = _Vamp.__name__
    return _Vamp


def with_dirichlet_vamp_prior(base_cls):
    """Class factory replacing ``Dir(1,...,1)`` with a Dirichlet VampPrior.

    The wrapped model retains a Dirichlet posterior
    ``q(u|x,s)=Dir(alpha(x,s))``. Its analytic KL against the uniform simplex
    prior is replaced by the one-sample Monte-Carlo estimate

        E_q[log q(u|x,s) - log 1/K sum_k q(u|pseudo_k)].

    Prior generation samples from that same mixture, so the fitted objective
    and the distribution used by ``generate(mode="prior")`` agree.
    """

    class _DirichletVamp(base_cls):
        def __init__(self, *args, n_pseudo: int = 100, pseudo_init=None,
                     pseudo_counts=None, pseudo_cov: str = "marginal", **kwargs):
            requested = kwargs.get("u_prior", "dirichlet")
            if requested != "dirichlet":
                raise ValueError(
                    "Dirichlet VampPrior requires u_prior='dirichlet' in the "
                    f"wrapped constructor, got {requested!r}.")
            kwargs["u_prior"] = "dirichlet"
            super().__init__(*args, **kwargs)
            if getattr(self, "u_dirichlet", None) is None:
                raise ValueError("Dirichlet VampPrior did not build a Dirichlet latent")
            if pseudo_init is None and pseudo_counts is not None:
                with torch.no_grad():
                    pseudo_init = self._feature(pseudo_counts)
            if pseudo_init is None:
                raise ValueError(
                    "pseudo_init or pseudo_counts is required for a Dirichlet "
                    "VampPrior")
            if pseudo_init.shape[0] < n_pseudo:
                raise ValueError(f"pseudo_init has {pseudo_init.shape[0]} rows, "
                                 f"need >= n_pseudo={n_pseudo}")
            if getattr(self, "free_bits", 0.0):
                raise ValueError(
                    "free_bits is undefined under a Dirichlet mixture prior; "
                    "set free_bits=0.")
            self.vamp = DirichletVampPrior(
                pseudo_init[:n_pseudo], pseudo_cov)

        def elbo(self, counts, s=None, beta: float = 1.0, n_train: int = None,
                 subj=None):
            loss, diag = super().elbo(counts, s, beta, n_train, subj)
            h = self._enc_hidden(counts, s)
            alpha = self.u_dirichlet.concentration(h)
            u = self.u_dirichlet.rsample(alpha)
            kl_uniform = self.u_dirichlet.kl(alpha)
            log_q = torch.distributions.Dirichlet(alpha).log_prob(u)
            kl_vamp = (log_q - self.vamp.log_prob(u, self)).mean()
            diag = dict(diag)
            diag["kl"] = kl_vamp.detach()
            return loss + beta * (kl_vamp - kl_uniform), diag

        @torch.no_grad()
        def sample_u_prior(self, n: int, device=None):
            return self.vamp.sample(n, self)

        @torch.no_grad()
        def generate(self, batch_id, n, mode="prior", vamp_counts=None,
                     vamp_s=None, return_counts=False, depth=None,
                     apply_gate=True, cov_free=False, **kw):
            # The parent's prior path already calls our sample_u_prior override.
            if mode != "vamp":
                return super().generate(
                    batch_id, n, mode=mode, vamp_counts=vamp_counts,
                    vamp_s=vamp_s, return_counts=return_counts, depth=depth,
                    apply_gate=apply_gate, cov_free=cov_free, **kw)

            # The generic mode="vamp" path calls encode()+Gaussian reparam().
            # A Dirichlet posterior instead needs alpha and Dirichlet.rsample().
            if vamp_counts is None:
                raise ValueError("mode='vamp' needs vamp_counts")
            device = self.enc_mu.weight.device
            idx = torch.randint(0, vamp_counts.shape[0], (n,), device=device)
            s_enc = vamp_s[idx].to(device) if vamp_s is not None else None
            h = self._enc_hidden(vamp_counts[idx].to(device), s_enc)
            u = self.u_dirichlet.rsample(self.u_dirichlet.concentration(h))
            s_tgt = torch.full((n,), int(batch_id), dtype=torch.long, device=device)
            z = u if cov_free else self._apply_uz(u, s_tgt, sample=True)
            z = gen_subject_re(self, z, n, device)
            props = self._tail(self._gated_props(z, s_tgt, apply_gate, **kw))
            if return_counts:
                from .tree import sample_counts
                d = depth if depth is not None else self._resolve_depth(
                    n=n, batch_id=batch_id, z=z, s=s_tgt)
                return props, emit_counts(self, props, d)
            return props

    _DirichletVamp.__name__ = f"DirichletVamp{base_cls.__name__}"
    _DirichletVamp.__qualname__ = _DirichletVamp.__name__
    return _DirichletVamp

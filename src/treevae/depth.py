"""
treevae/depth.py — Poisson machinery for the sequencing depth N.

TWO DIFFERENT THINGS LIVE HERE, and they must not be confused.

1. ``poisson_log_prob`` / ``poisson_log_prob_sum`` — the Poisson log-pmf, in
   float64. Used by every model that puts a Poisson anywhere: the faithful PLN
   family in ``pln.py`` (where the Poisson is the LIKELIHOOD of the counts
   themselves) and the ``poisson_depth`` ablation below (where it is the
   likelihood of the TOTAL only).

2. ``PoissonTotal`` — a scalar log-normal Poisson head for N, decoded from z:

       phi_0 | z ~ N(mu_0(z), sigma_0^2),   N | phi_0 ~ Poisson(exp(phi_0))

   attached to LN / LTN by ``poisson_depth=True`` (model.py). This is the
   "LN/LTN with a Poisson start" ablation: the composition half is untouched
   and the total gets a generative model instead of being conditioned on /
   bootstrapped. It is deliberately NOT the PLN model — phi_0 is an INDEPENDENT
   scalar latent, not ``log sum_k exp(phi_k)`` of the same K-vector of log
   rates, so the induced law on the taxon log-rates is not jointly Gaussian.
   ``pln.py`` implements the model where it is.

Both formerly lived in ``pln.py``; they moved here on 2026-09-08 so that
``model.py`` can import them without a circular import (``pln.py`` imports
``model.py``).
"""

from __future__ import annotations

import torch
import torch.nn as nn

#: Numerical bounds only.  The variational objective below is allowed to choose
#: a nearly-Poisson limit when the data support it; this lower bound sits far
#: below any value real depth over-dispersion would need.
MIN_LOG_TOTAL_LOG_STD = -10.0
MAX_LOG_TOTAL_LOG_STD = 3.0
TOTAL_POSTERIOR_ITERS = 12

#: exp() guard for log rates: exp(50) ~ 5e21, far above any real depth, and
#: keeps the objective finite while a badly initialised head travels.
MAX_LOG_RATE = 50.0


def poisson_log_prob(n_obs: torch.Tensor, log_rate: torch.Tensor) -> torch.Tensor:
    """log Poisson(n_obs ; exp(log_rate)), elementwise.

    ``lgamma`` is taken in float64: real cMD depths reach 4.8e8, where
    lgamma(N+1) is ~9e9 and float32 carries ~7 significant digits -- not enough
    to compare two depth models by, and not enough for the term to be a stable
    part of an objective either.  The other two terms are exact in float32 but
    are promoted alongside it so the sum is formed once, in one precision.

    CLAMPED AT ``MAX_LOG_RATE`` (2026-09-08). Without it this returns -inf once
    log_rate passes ~88: exp() is computed in float64, where it is fine, but the
    cast back to float32 overflows (float32 max 3.4e38 = exp(88.7)). An -inf in
    the objective makes the backward pass produce NaN parameters, and the crash
    then surfaces somewhere unrelated -- for PLN-Tree it appeared as a NaN
    ``eps`` inside the u->z conditioner, two layers away from the cause.
    The clamp costs nothing real: cMD's deepest row is 4.8e8 reads, log_rate
    ~20, and exp(50) = 5.2e21 is still comfortably inside float32. Every other
    exp of a log-rate in this module and in pln.py already clamps here; this
    function was the one that did not.
    """
    n64 = n_obs.double()
    lr64 = log_rate.double().clamp(max=MAX_LOG_RATE)
    return (n64 * lr64 - lr64.exp() - torch.lgamma(n64 + 1.0)).float()


def poisson_log_prob_sum(counts: torch.Tensor, log_rate: torch.Tensor,
                         drop_constant: bool = False) -> torch.Tensor:
    """Row sum of the independent-Poisson log-pmf, ``(B, K) -> (B,)``.

    The reduction happens in float64 BEFORE the cast back: a single cMD row
    contributes K terms of order 1e8 whose float32 sum would lose most of its
    significant digits.  ``drop_constant`` omits ``-lgamma(x+1)``, which is a
    data constant in x and therefore irrelevant to the gradient (the tree /
    flat multinomial likelihoods in this repo drop their own coefficient the
    same way); it is kept by DEFAULT because the PLN reconstruction term is
    reported as a real log-likelihood.

    CLAMPED AT ``MAX_LOG_RATE``, for the same reason ``poisson_log_prob`` is:
    exp() is exact in float64 but the cast back to float32 overflows past
    log_rate ~88.7, and an inf in the objective produces NaN parameters. PLN's
    own caller already clamps ``phi`` in ``decode()``, so this is defence in
    depth rather than a live fix -- but a caller-side guarantee is the kind that
    goes missing, which is precisely what happened on PLN-Tree's root rate.
    """
    x64 = counts.double()
    lr64 = log_rate.double().clamp(max=MAX_LOG_RATE)
    term = x64 * lr64 - lr64.exp()
    if not drop_constant:
        term = term - torch.lgamma(x64 + 1.0)
    return term.sum(-1).float()


class PoissonTotal(nn.Module):
    """The log-normal Poisson rate for the TOTAL count N (the ``poisson_depth``
    ablation; see the module docstring for why this is not PLN).

    ``mu_0`` is decoded from z and ``log_sigma0`` is one global PRIOR parameter.
    The approximate posterior is sample-specific because it conditions on the
    observed N.  Its optimal Gaussian mean/variance for the scalar ELBO are
    found by a short differentiable fixed-point/Newton solve; no extra learned
    inference head (and therefore no new checkpoint parameters) is required.
    """

    def __init__(self, hidden: int, init_log_rate: float = 0.0):
        super().__init__()
        self.mu0 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.mu0.weight)
        # Start at the cohort's own mean log depth, so the Poisson term does not
        # spend its first epochs travelling several orders of magnitude.
        nn.init.constant_(self.mu0.bias, float(init_log_rate))
        self.log_sigma0 = nn.Parameter(torch.tensor(0.0))

    def prior_params(self, h_dec):
        """Return ``(mu, logvar)`` for p(phi_0 | z)."""
        mu = self.mu0(h_dec).squeeze(-1)
        log_std = self.log_sigma0.clamp(
            MIN_LOG_TOTAL_LOG_STD, MAX_LOG_TOTAL_LOG_STD)
        return mu, 2.0 * log_std

    def log_rate(self, h_dec, sample: bool = True):
        mu, logvar = self.prior_params(h_dec)
        if not sample:
            return mu
        return mu + (0.5 * logvar).exp() * torch.randn_like(mu)

    def posterior(self, n_obs, h_dec):
        """Gaussian q(phi_0 | N, z) that is stationary for the scalar ELBO.

        For q=N(m,v), p=N(mu,sigma^2), the two stationarity equations are

          exp(m + v/2) - N + (m-mu)/sigma^2 = 0
          1/v = exp(m + v/2) + 1/sigma^2.

        Alternating a Newton update for m with the closed-form fixed-point
        update for v converges rapidly here.  All calculations stay in float64:
        cMD totals reach 4.8e8, so the posterior variance can be below 1e-8.
        """
        n = n_obs.double().clamp_min(0.0)
        prior_mu, prior_logvar = self.prior_params(h_dec)
        mu = prior_mu.double()
        prior_var = prior_logvar.double().exp()
        prior_prec = prior_var.reciprocal()

        # Poisson curvature supplies an excellent initial variance; log(N+0.5)
        # is finite at N=0 and is already near the posterior mode at real depths.
        mean = torch.log(n + 0.5)
        var = (n + 0.5 + prior_prec).reciprocal()
        for _ in range(TOTAL_POSTERIOR_ITERS):
            rate = torch.exp((mean + 0.5 * var).clamp(max=MAX_LOG_RATE))
            grad = rate - n + (mean - mu) * prior_prec
            hess = rate + prior_prec
            mean = mean - (grad / hess).clamp(-5.0, 5.0)
            rate = torch.exp((mean + 0.5 * var).clamp(max=MAX_LOG_RATE))
            var = (rate + prior_prec).reciprocal()

        return mean, var.log(), mu, prior_logvar.double()

    def variational_nll(self, n_obs, h_dec):
        """Per-row negative ELBO and its reconstruction/KL components.

        E_q[exp(phi_0)] is analytic, so this estimator is deterministic and has
        no Monte-Carlo depth noise.  The returned tensors are float32 only after
        the large Poisson terms have cancelled in float64.
        """
        n = n_obs.double().clamp_min(0.0)
        q_mean, q_logvar, prior_mu, prior_logvar = self.posterior(n, h_dec)
        q_var, prior_var = q_logvar.exp(), prior_logvar.exp()
        expected_rate = torch.exp((q_mean + 0.5 * q_var).clamp(max=MAX_LOG_RATE))
        recon = expected_rate - n * q_mean + torch.lgamma(n + 1.0)
        kl = 0.5 * (prior_logvar - q_logvar
                    + (q_var + (q_mean - prior_mu).square()) / prior_var - 1.0)
        return (recon + kl).float(), recon.float(), kl.float()

    def prior_sigma(self):
        return self.log_sigma0.clamp(
            MIN_LOG_TOTAL_LOG_STD, MAX_LOG_TOTAL_LOG_STD).exp()

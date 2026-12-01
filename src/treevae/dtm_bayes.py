"""Single-population Dirichlet-tree multinomial (DTM), fitted without any network.

The model the LTN paper (Wang, Mao & Ma, arXiv 2106.15051) compares against,
in the parameterization of the reference package (MaStatLab/LTN utils.R
``dtm_sim`` / ``dtm_mom``): every interior node A has a mean theta_A and a
concentration tau_A, and for each sample i

    theta_i(A) ~ Beta(theta_A tau_A, (1 - theta_A) tau_A)
    y_i(A_l) | y_i(A), theta_i(A) ~ Binomial(y_i(A), theta_i(A))

Integrating theta_i(A) out leaves an independent Beta-Binomial at every node,
so the nodes are fitted separately:

  * ``fit_mle``    exact maximum likelihood per node (L-BFGS on logit theta, log tau)
  * ``fit_bayes``  posterior by random-walk Metropolis per node on (logit theta,
                   log tau), all nodes in parallel, proposal scale adapted during
                   burn-in only (then fixed, so the chain targets the exact posterior).
                   Priors: theta_A ~ Uniform(0, 1), log tau_A ~ N(log 10, 3^2).

Generation draws theta_i(A) from the Beta at a posterior draw, takes leaf
proportions down the tree and Multinomial counts. Reconstruction of an observed
row is exact: theta_i(A) | y_i ~ Beta(a + y_i(A_l), b + y_i(A) - y_i(A_l)).
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln, expit
from scipy.optimize import minimize

LOG_TAU_PRIOR = (np.log(10.0), 3.0)


def _ab(eta):
    """eta (..., p, 2) = (logit theta, log tau) -> (a, b)."""
    th, tau = expit(eta[..., 0]), np.exp(eta[..., 1])
    return th * tau, (1 - th) * tau


def loglik(eta, Y, YL):
    """Beta-Binomial log-likelihood per node, summed over samples: (p,).
    Binomial coefficients omitted (they do not depend on the parameters)."""
    a, b = _ab(eta)                                   # (p,)
    YR = Y - YL
    ll = (gammaln(YL + a) + gammaln(YR + b) - gammaln(Y + a + b)
          - gammaln(a) - gammaln(b) + gammaln(a + b))
    return np.where(Y > 0, ll, 0.0).sum(0)


def logprior(eta):
    th = expit(eta[..., 0])
    m, s = LOG_TAU_PRIOR
    # Uniform(0,1) on theta -> density theta(1-theta) on logit theta
    return np.log(th) + np.log1p(-th) - 0.5 * ((eta[..., 1] - m) / s) ** 2


def init_eta(Y, YL):
    """Method of moments start, like dtm_mom (pseudocount 0.5 on zero counts)."""
    yl = np.where(YL == 0, 0.5, YL); yr = np.where(Y - YL == 0, 0.5, Y - YL); n = yl + yr
    r = yl / n
    th = np.clip(r.mean(0), 1e-4, 1 - 1e-4)
    v = r.var(0) + 1e-12
    tau = np.clip(th * (1 - th) / v - 1, 1e-2, 1e6)
    return np.stack([np.log(th / (1 - th)), np.log(tau)], -1)


def fit_mle(Y, YL):
    eta0 = init_eta(Y, YL); out = np.empty_like(eta0)
    for j in range(Y.shape[1]):
        f = lambda e: -loglik(e[None, :], Y[:, [j]], YL[:, [j]])[0]
        out[j] = minimize(f, eta0[j], method='L-BFGS-B',
                          bounds=[(-30, 30), (-10, 20)]).x
    return out


def fit_bayes(Y, YL, n_iter=6000, burn=2000, thin=4, seed=0, target=0.3):
    rng = np.random.default_rng(seed)
    eta = init_eta(Y, YL) + rng.normal(0, 0.5, (Y.shape[1], 2))   # dispersed starts for R-hat
    lp = loglik(eta, Y, YL) + logprior(eta)
    step = np.full(Y.shape[1], 0.3); acc = np.zeros(Y.shape[1]); draws = []
    for it in range(1, n_iter + 1):
        prop = eta + step[:, None] * rng.standard_normal(eta.shape)
        lpp = loglik(prop, Y, YL) + logprior(prop)
        ok = np.log(rng.random(len(lp))) < lpp - lp
        eta[ok], lp[ok] = prop[ok], lpp[ok]; acc += ok
        if it <= burn and it % 50 == 0:                        # adapt during burn-in only
            rate = acc / 50; step *= np.exp(np.clip(rate - target, -0.5, 0.5)); acc[:] = 0
        if it > burn and (it - burn) % thin == 0:
            draws.append(eta.copy())
    return np.asarray(draws)


def _log_gamma(shape, rng):
    """log of a Gamma(shape, 1) draw, finite even for tiny shapes:
    X = G * U^(1/shape) with G ~ Gamma(shape + 1) (Marsaglia & Tsang's boost)."""
    return np.log(rng.gamma(shape + 1.0)) + np.log(rng.random(np.shape(shape))) / shape


def log_beta(a, b, rng):
    """(log theta, log(1 - theta)) for theta ~ Beta(a, b), exact in log space, so a
    share far below double precision stays finite (no -inf * 0 = NaN downstream)."""
    lx, ly = _log_gamma(a, rng), _log_gamma(b, rng)
    lz = np.logaddexp(lx, ly)
    return lx - lz, ly - lz


def leaf_props(log_th, log_1m, left_mask, parent_mask):
    """Split shares in log space (n, p) -> leaf proportions (n, K)."""
    L = np.asarray(left_mask, np.float64); R = np.asarray(parent_mask, np.float64) - L
    logp = log_th @ L + log_1m @ R
    p = np.exp(logp - logp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def generate(draws, n, depth, left_mask, parent_mask, rng):
    eta = draws[rng.integers(0, len(draws), n)]                # (n, p, 2)
    a, b = _ab(eta)
    props = leaf_props(*log_beta(a, b, rng), left_mask, parent_mask)
    return np.stack([rng.multinomial(int(depth), q) for q in props])


# ── single-population Dirichlet-multinomial (DM), no tree ────────────────────
#   p_i ~ Dirichlet(alpha),  x_i | p_i ~ Multinomial(n_i, p_i)
#   prior log alpha_k ~ N(log 0.1, 3^2)

LOG_ALPHA_PRIOR = (np.log(0.1), 3.0)


def dm_loglik(alpha, X):
    n, a0 = X.sum(1), alpha.sum()
    return float(len(X) * gammaln(a0) - gammaln(n + a0).sum() + (gammaln(X + alpha) - gammaln(alpha)).sum())


def dm_fit_mle(X):
    from scipy.special import digamma
    n = X.sum(1)
    def f(la):
        al = np.exp(la); a0 = al.sum()
        v = -(len(X) * gammaln(a0) - gammaln(n + a0).sum() + (gammaln(X + al) - gammaln(al)).sum())
        g = len(X) * digamma(a0) - digamma(n + a0).sum() + (digamma(X + al) - digamma(al)).sum(0)
        return v, -(g * al)
    P = X / n[:, None]
    la0 = np.log(np.clip(P.mean(0), 1e-8, None) * 1.0)               # mean proportions, total concentration 1
    return np.exp(minimize(f, la0, jac=True, method='L-BFGS-B', bounds=[(-25, 15)] * X.shape[1]).x)


def dm_fit_bayes(X, n_iter=6000, burn=2000, thin=4, seed=0, target=0.4, init=None):
    """Metropolis-within-Gibbs on log alpha_k, one taxon at a time; only alpha_k's
    own terms and the shared alpha_0 terms are recomputed. Scales adapt in burn-in only."""
    rng = np.random.default_rng(seed)
    N, K = X.shape; n = X.sum(1)
    la = np.log(init if init is not None else dm_fit_mle(X)) + rng.normal(0, 0.3, K)
    m, s = LOG_ALPHA_PRIOR
    al = np.exp(la); a0 = al.sum()
    own = (gammaln(X + al) - gammaln(al)).sum(0)                     # per-taxon terms (K,)
    step = np.full(K, 0.5); acc = np.zeros(K); draws = []
    shared = lambda a0: N * gammaln(a0) - gammaln(n + a0).sum()
    for it in range(1, n_iter + 1):
        sh = shared(a0)
        for k in range(K):
            lk = la[k] + step[k] * rng.standard_normal()
            ak = np.exp(lk); a0p = a0 - al[k] + ak
            ownp = (gammaln(X[:, k] + ak) - gammaln(ak)).sum(); shp = shared(a0p)
            d = (shp - sh) + (ownp - own[k]) - 0.5 * (((lk - m) / s) ** 2 - ((la[k] - m) / s) ** 2)
            if np.log(rng.random()) < d:
                la[k], al[k], a0, own[k], sh = lk, ak, a0p, ownp, shp; acc[k] += 1
        if it <= burn and it % 50 == 0:
            step *= np.exp(np.clip(acc / 50 - target, -0.5, 0.5)); acc[:] = 0
        if it > burn and (it - burn) % thin == 0:
            draws.append(al.copy())
    return np.asarray(draws)


def dm_log_dirichlet(alpha, rng):
    lg = _log_gamma(alpha, rng)
    return lg - np.logaddexp.reduce(lg, axis=-1, keepdims=True)


def dm_generate(draws, n, depth, rng):
    al = draws[rng.integers(0, len(draws), n)]
    props = np.exp(dm_log_dirichlet(al, rng))
    return np.stack([rng.multinomial(int(depth), q / q.sum()) for q in props])


def dm_reconstruct(draw, X, depth, rng):
    props = np.exp(dm_log_dirichlet(draw[None, :] + X, rng))
    return np.stack([rng.multinomial(int(depth), q / q.sum()) for q in props])


def reconstruct(draw, Y, YL, depth, left_mask, parent_mask, rng):
    """theta_i(A) | y_i ~ Beta(a + y_l, b + y_r) at one posterior draw, then counts."""
    a, b = _ab(draw)
    props = leaf_props(*log_beta(a + YL, b + (Y - YL), rng), left_mask, parent_mask)
    return np.stack([rng.multinomial(int(depth), q) for q in props])

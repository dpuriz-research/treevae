"""Logistic-tree normal (LTN) model fitted by Polya-Gamma Gibbs sampling.

A port of MaStatLab/LTN ``gibbs_glasso`` (R/gibbs_glasso.R, called by
``gibbs_ltn``), the sampler of Wang, Mao & Ma, "A tree-based model for
addressing sparsity and taxa covariance in microbiome compositional count
data" (arXiv 2106.15051), for ONE population (no covariates):

    y_i(A_l) | y_i(A), psi_i(A) ~ Binomial(y_i(A), sigmoid(psi_i(A)))   each interior node A
    psi_i ~ N(mu, Omega^{-1})
    mu ~ N(0, 5 I)                                   (the reference's Lam = diag(5))
    Omega ~ graphical lasso(lambda)                  (Wang 2012)
        p(Omega | lambda) ∝ prod_{j<k} DE(omega_jk | lambda) prod_j EXP(omega_jj | lambda/2) 1[Omega > 0]

Polya-Gamma augmentation (Polson, Scott & Windle 2013) makes every update
conjugate. One sweep, in the reference's order:

    w_i(A)  ~ PG(y_i(A), psi_i(A))                   only where y_i(A) > 0, else 0
    psi_i   ~ N(V_i (Omega mu + kappa_i), V_i),      V_i = (Omega + diag(w_i))^{-1},
                                                     kappa_i = y_i(A_l) - y_i(A)/2
    mu      ~ N(C Omega sum_i psi_i, C),             C = (I/5 + N Omega)^{-1}
    Omega, tau  Wang (2012) block Gibbs on S = sum_i (psi_i - mu)(psi_i - mu)^T:
        for each column k: gamma ~ Gamma(N/2 + 1, rate (s_kk + lambda)/2),
            C_k = ((s_kk + lambda) Omega_11^{-1} + diag(tau_k)^{-1})^{-1},
            beta ~ N(-C_k s_21, C_k),  omega_12 = beta,
            omega_kk = gamma + beta^T Omega_11^{-1} beta
        1/tau_jk ~ InverseGaussian(mean sqrt(lambda^2 / omega_jk^2), shape lambda^2)
    lambda   fixed (gibbs_ltn's default 10), or with lambda ~ Gamma(r, s):
             lambda ~ Gamma(r + p(p+1)/2, rate s + sum|Omega|/2),
             drawn BEFORE refreshing tau, because this conditional integrates
             tau out. Tau must then be drawn using the new lambda.

Differences from the R code:
  * the reference's lambda hyperprior update never runs (``lambda`` is
    overwritten with a number before the ``lambda=='hp'`` test), so its
    'hp' mode keeps the initial Gamma(1, 0.01) draw fixed; here the update
    runs when a hyperprior is requested. Its marginal lambda update is followed
    by tau | Omega, lambda; reversing these two steps is not invariant for the
    augmented target (independently checked by audit_ltn_hyperprior.py).
  * PG draws use the ``polyagamma`` package (Devroye / saddle-point / normal
    hybrid, as BayesLogit::rpg) instead of BayesLogit;
  * the psi update is vectorized over samples.
"""
from __future__ import annotations

import numpy as np

try:
    from polyagamma import random_polyagamma
except ImportError as e:  # pragma: no cover
    raise ImportError("ltn_gibbs needs the 'polyagamma' package (pip install polyagamma)") from e

MU_PRIOR_VAR = 5.0
SAMPLER_VERSION = 'ltn_pg_glasso_v2_collapsed_lambda'

# polyagamma 2.0.2's default (hybrid) sampler is WRONG at large tilts: checked against
# the exact PG moments (2026-11-10), it returns a constant at h=1, |z|>=200; draws with
# ~1% of the true variance at h in [13, 100], |z| >= 40-60; and draws with NO variance at
# h >= 1000, |z| >= 40. It is accurate for |z| < 20 at every h tested (1 to 1e5).
# pg='robust' (LTNGibbs / draw_pg) replaces draws with |z| >= PG_SAFE_Z by the series
# sampler below. The default stays 'polyagamma' so existing chains are reproducible.
PG_SAFE_Z = 20.0
PG_TERMS = 200


# ── data ─────────────────────────────────────────────────────────────────────

def node_counts(counts: np.ndarray, left_mask: np.ndarray, parent_mask: np.ndarray):
    """Leaf counts (N, K) -> (Y, YL): y_i(A) and y_i(A_l) for every interior node (N, p)."""
    counts = np.asarray(counts, dtype=np.float64)
    return counts @ np.asarray(parent_mask, np.float64).T, counts @ np.asarray(left_mask, np.float64).T


def psi_to_props(psi: np.ndarray, left_mask: np.ndarray, parent_mask: np.ndarray) -> np.ndarray:
    """Node log-odds (N, p) -> leaf proportions (N, K): product of the split
    probabilities on each leaf's root-to-leaf path."""
    L = np.asarray(left_mask, np.float64); R = np.asarray(parent_mask, np.float64) - L
    logp = -np.logaddexp(0.0, -psi) @ L - np.logaddexp(0.0, psi) @ R     # log sigmoid(+-psi)
    p = np.exp(logp - logp.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def init_psi(Y: np.ndarray, YL: np.ndarray) -> np.ndarray:
    """The reference's start: empirical logit of y(A_l)/y(A), +-5 at 0/1, 0 where y(A) = 0."""
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(Y > 0, YL / np.where(Y > 0, Y, 1), np.nan)
    psi = np.zeros_like(Y)
    inner = (r > 0) & (r < 1)
    psi[inner] = np.log(r[inner] / (1 - r[inner]))
    psi[r == 0] = -5.0
    psi[r == 1] = 5.0
    return psi


def init_psi_logn(Y: np.ndarray, YL: np.ndarray) -> np.ndarray:
    """A start closer to the posterior at high depth: 0 of n (n of n) to the left
    starts at -log(n+1) (+log(n+1)), where the single-node posterior sits, instead
    of the reference's -5 (+5); other splits at the continuity-corrected logit."""
    psi = np.log((YL + 0.5) / (Y - YL + 0.5))
    psi = np.where((Y > 0) & (YL == 0), -np.log(Y + 1), psi)
    psi = np.where((Y > 0) & (YL == Y), np.log(Y + 1), psi)
    return np.where(Y > 0, psi, 0.0)


# ── the conditional updates ──────────────────────────────────────────────────

def pg_moments(h, z):
    """Exact mean and variance of PG(h, z), stable for large |z|."""
    h = np.asarray(h, np.float64); z = np.abs(np.asarray(z, np.float64))
    small = z < 1e-4
    zs = np.where(small, 1.0, z)
    t = np.tanh(zs / 2); sech2 = 1.0 / np.cosh(np.minimum(zs / 2, 350.0)) ** 2
    mean = np.where(small, h / 4, h / (2 * zs) * t)
    var = np.where(small, h / 24, h / (4 * zs ** 3) * (2 * t - zs * sech2))
    return mean, var


def pg_series(h, z, rng, terms: int = PG_TERMS, chunk: int = 20000) -> np.ndarray:
    """PG(h, z) by its series representation (Polson, Scott & Windle 2013, eq. 1):
        (1 / 2 pi^2) sum_k G_k / ((k - 1/2)^2 + z^2 / (4 pi^2)),  G_k ~ Gamma(h, 1).
    The first `terms` terms are drawn exactly; the remainder, a sum of many small
    independent gammas, is replaced by one Gamma with its exact mean and variance."""
    h = np.atleast_1d(np.asarray(h, np.float64)); z = np.atleast_1d(np.abs(np.asarray(z, np.float64)))
    out = np.empty(len(h))
    k2 = (np.arange(1, terms + 1) - 0.5) ** 2
    m_tot, v_tot = pg_moments(h, z)
    for s in range(0, len(h), chunk):
        hh, zz = h[s:s + chunk], z[s:s + chunk]
        d = 2 * np.pi ** 2 * (k2[None, :] + (zz[:, None] / (2 * np.pi)) ** 2)
        head = (rng.gamma(np.broadcast_to(hh[:, None], d.shape), 1.0) / d).sum(1)
        m_tail = m_tot[s:s + chunk] - hh * (1 / d).sum(1)
        v_tail = v_tot[s:s + chunk] - hh * (1 / d ** 2).sum(1)
        ok = (m_tail > 0) & (v_tail > 0)
        tail = np.zeros(len(hh))
        if ok.any():
            tail[ok] = rng.gamma(m_tail[ok] ** 2 / v_tail[ok], v_tail[ok] / m_tail[ok])
        out[s:s + chunk] = head + tail
    return out


def draw_pg(Y: np.ndarray, psi: np.ndarray, rng, robust: bool = False) -> np.ndarray:
    """w ~ PG(y(A), psi(A)) where y(A) > 0; 0 elsewhere (those nodes carry no data).
    robust=True routes |psi| >= PG_SAFE_Z to pg_series (see the note on PG_SAFE_Z)."""
    w = np.zeros_like(psi)
    m = Y > 0
    if m.any():
        if robust:
            big = m & (np.abs(psi) >= PG_SAFE_Z); m = m & ~big
            if big.any():
                w[big] = pg_series(Y[big], psi[big], rng)
        if m.any():
            w[m] = random_polyagamma(Y[m], psi[m], random_state=rng)
    return w


def draw_psi(kappa: np.ndarray, w: np.ndarray, Omega: np.ndarray, mu: np.ndarray, rng) -> np.ndarray:
    """psi_i ~ N(V_i (Omega mu + kappa_i), V_i), V_i = (Omega + diag(w_i))^{-1}, all i at once."""
    import torch
    N, p = kappa.shape
    P = np.broadcast_to(Omega, (N, p, p)).copy()
    P[:, np.arange(p), np.arange(p)] += w
    Lc = torch.linalg.cholesky(torch.from_numpy(P))                 # P_i = L_i L_i^T, batched
    b = torch.from_numpy((Omega @ mu)[None, :] + kappa)[..., None]
    mean = torch.cholesky_solve(b, Lc)[..., 0]                      # P_i^{-1} (Omega mu + kappa_i)
    z = torch.from_numpy(rng.standard_normal((N, p)))[..., None]
    noise = torch.linalg.solve_triangular(Lc.transpose(-1, -2), z, upper=True)[..., 0]   # L_i^-T z ~ N(0, P_i^-1)
    return (mean + noise).numpy()


def draw_mu(psi: np.ndarray, Omega: np.ndarray, rng, prior_var: float = MU_PRIOR_VAR) -> np.ndarray:
    """mu ~ N(C Omega sum_i psi_i, C), C = (I/prior_var + N Omega)^{-1}."""
    N, p = psi.shape
    prec = np.eye(p) / prior_var + N * Omega
    Lc = np.linalg.cholesky(prec)
    mean = np.linalg.solve(prec, Omega @ psi.sum(0))
    return mean + np.linalg.solve(Lc.T, rng.standard_normal(p))


def draw_omega(S: np.ndarray, n: int, Omega: np.ndarray, tau: np.ndarray, lam: float, rng,
               return_sigma: bool = False):
    """One sweep of Wang (2012)'s block Gibbs for Omega | S, tau, lambda (the reference's step 1).

    Same conditionals as the R code, computed as Wang (2012, sec. 3.2) does:
    Sigma = Omega^{-1} is carried through the sweep, Omega_11^{-1} comes from it
    as Sigma_11 - sigma_12 sigma_12^T / sigma_22 (O(p^2)), Sigma is updated by
    the rank-one formulas after each column, and beta ~ N(-C s_21, C) is drawn
    through the Cholesky factor of C^{-1}. The R code re-inverts Omega_11 and
    draws beta by SVD for every column, O(p^4) per sweep with a large constant."""
    Omega = Omega.copy()
    p = Omega.shape[0]
    if p == 1:
        Omega[0, 0] = rng.gamma(n / 2 + 1, 2.0 / (S[0, 0] + lam))
        return (Omega, 1.0 / Omega) if return_sigma else Omega
    Sig = np.linalg.inv(Omega); Sig = (Sig + Sig.T) / 2
    for k in range(p):
        idx = np.r_[0:k, k + 1:p]
        s22 = S[k, k]
        gam = rng.gamma(n / 2 + 1, 2.0 / (s22 + lam))              # shape, scale = 1/rate
        s12 = Sig[idx, k]
        O11inv = Sig[np.ix_(idx, idx)] - np.outer(s12, s12) / Sig[k, k]
        A = (s22 + lam) * O11inv + np.diag(1.0 / tau[idx, k])       # C^{-1}
        A = (A + A.T) / 2
        Lc = np.linalg.cholesky(A)
        mean = -np.linalg.solve(A, S[idx, k])
        beta = mean + np.linalg.solve(Lc.T, rng.standard_normal(p - 1))
        Omega[idx, k] = beta
        Omega[k, idx] = beta
        Ob = O11inv @ beta
        Omega[k, k] = gam + beta @ Ob
        # Sigma for the new Omega: Schur complement of the k-th block is gam
        Sig[np.ix_(idx, idx)] = O11inv + np.outer(Ob, Ob) / gam
        Sig[idx, k] = -Ob / gam
        Sig[k, idx] = -Ob / gam
        Sig[k, k] = 1.0 / gam
    return (Omega, Sig) if return_sigma else Omega


def draw_tau(Omega: np.ndarray, lam: float, rng) -> np.ndarray:
    """1/tau_jk ~ InverseGaussian(mean sqrt(lambda^2/omega_jk^2), shape lambda^2) (step 2)."""
    p = Omega.shape[0]
    tau = np.zeros((p, p))
    iu = np.triu_indices(p, 1)
    if len(iu[0]):
        u = rng.wald(np.sqrt(lam ** 2 / np.maximum(Omega[iu] ** 2, 1e-300)), lam ** 2)
        tau[iu] = 1.0 / u
        tau[iu[1], iu[0]] = 1.0 / u
    return tau


def draw_omega_diag(S: np.ndarray, n: int, rng, c0: float = 1.0, d0: float = 0.001) -> np.ndarray:
    """Diagonal Omega (independent nodes): omega_jj ~ Gamma(c0, rate d0), so
    omega_jj | psi ~ Gamma(c0 + n/2, rate d0 + S_jj/2). The prior and update the
    reference package uses for its per-node noise precisions (ltnme / gibbs_crossgroup)."""
    return np.diag(rng.gamma(c0 + n / 2, 1.0 / (d0 + np.diag(S) / 2)))


def draw_lambda(Omega: np.ndarray, r: float, s: float, rng) -> float:
    """lambda ~ Gamma(r + p(p+1)/2, rate s + sum|Omega|/2) (Wang 2012; see module note)."""
    p = Omega.shape[0]
    return float(rng.gamma(r + p * (p + 1) / 2, 1.0 / (s + np.abs(Omega).sum() / 2)))


# ── the sampler ──────────────────────────────────────────────────────────────

class LTNGibbs:
    """Single-population LTN, Polya-Gamma Gibbs (MaStatLab/LTN gibbs_glasso)."""

    def __init__(self, lam: float | None = 10.0, lam_prior=(1.0, 0.01), mu_prior_var: float = MU_PRIOR_VAR,
                 seed: int = 1, init: str = 'reference', cov: str = 'glasso', pg: str = 'polyagamma'):
        if pg not in ('polyagamma', 'robust'):
            raise ValueError("pg must be 'polyagamma' (library default) or 'robust' (series sampler at large |psi|)")
        self.pg_robust = pg == 'robust'
        if cov not in ('glasso', 'diag'):
            raise ValueError("cov must be 'glasso' (gibbs_ltn) or 'diag' (independent nodes)")
        self.cov = cov
        self.fixed_lam = lam is not None
        self.lam0 = lam
        self.r, self.s = lam_prior
        self.mu_prior_var = mu_prior_var
        self.rng = np.random.default_rng(seed)
        if init not in ('reference', 'logn'):
            raise ValueError("init must be 'reference' (the R code's start) or 'logn'")
        self.init_mode = init

    def init(self, Y: np.ndarray, YL: np.ndarray):
        rng = self.rng
        self.Y, self.YL = np.asarray(Y, np.float64), np.asarray(YL, np.float64)
        self.kappa = self.YL - self.Y / 2
        self.N, self.p = self.Y.shape
        self.lam = self.lam0 if self.fixed_lam else float(rng.gamma(self.r, 1.0 / self.s))
        if self.init_mode == 'reference':
            g = rng.standard_normal((self.p + 2, self.p))           # Wishart(p + 2, I)
            self.Omega = g.T @ g
            self.psi = init_psi(self.Y, self.YL)
            self.mu = np.zeros(self.p)
        else:                                                       # moments of the 'logn' start, jittered per chain
            self.psi = init_psi_logn(self.Y, self.YL) + rng.normal(0, 0.3, self.Y.shape)
            self.mu = self.psi.mean(0)
            self.Omega = np.linalg.inv(np.cov(self.psi, rowvar=False) + 0.1 * np.eye(self.p))
            self.Omega = (self.Omega + self.Omega.T) / 2
        if self.cov == 'diag':
            self.Omega = np.diag(np.diag(self.Omega))
        self.tau = draw_tau(self.Omega, self.lam, rng)
        return self

    def step(self):
        rng = self.rng
        observed = self.Y > 0
        large = observed & (np.abs(self.psi) >= PG_SAFE_Z)
        self.pg_observed_draws = getattr(self, 'pg_observed_draws', 0) + int(observed.sum())
        self.pg_large_draws = getattr(self, 'pg_large_draws', 0) + int(large.sum())
        if observed.any():
            self.pg_max_abs_tilt = max(getattr(self, 'pg_max_abs_tilt', 0.), float(np.abs(self.psi[observed]).max()))
        self.w = draw_pg(self.Y, self.psi, rng, robust=self.pg_robust)
        self.psi = draw_psi(self.kappa, self.w, self.Omega, self.mu, rng)
        self.mu = draw_mu(self.psi, self.Omega, rng, self.mu_prior_var)
        d = self.psi - self.mu
        if self.cov == 'diag':
            self.Omega = draw_omega_diag(d.T @ d, self.N, rng)
            return
        self.Omega = draw_omega(d.T @ d, self.N, self.Omega, self.tau, self.lam, rng)
        if not self.fixed_lam:
            # Partially collapsed update: lambda | Omega marginalizes tau.
            # Refresh tau with the NEW lambda before any update consumes it.
            self.lam = draw_lambda(self.Omega, self.r, self.s, rng)
        self.tau = draw_tau(self.Omega, self.lam, rng)

    def run(self, Y, YL, n_iter: int, burn: int = 0, thin: int = 1, keep_psi: bool = False, log_every: int = 0):
        """Run the chain; return post-burn-in draws of mu, Omega, lambda (and psi)."""
        self.init(Y, YL)
        out = dict(mu=[], Omega=[], lam=[], psi=[])
        for it in range(1, n_iter + 1):
            self.step()
            if it > burn and (it - burn) % thin == 0:
                out['mu'].append(self.mu.copy()); out['Omega'].append(self.Omega.copy()); out['lam'].append(self.lam)
                if keep_psi:
                    out['psi'].append(self.psi.copy())
            if log_every and it % log_every == 0:
                print(f'iter {it}/{n_iter}', flush=True)
        return {k: np.asarray(v) for k, v in out.items() if len(v)}


# ── generation from posterior draws ──────────────────────────────────────────

def generate(draws: dict, n: int, depth, left_mask, parent_mask, rng) -> np.ndarray:
    """Posterior predictive samples: each picks a random posterior draw (mu, Omega),
    psi ~ N(mu, Omega^{-1}), leaf proportions down the tree, Multinomial(depth) counts."""
    j = rng.integers(0, len(draws['mu']), n)
    p = draws['mu'].shape[1]
    psi = np.empty((n, p))
    for t in np.unique(j):
        rows = np.flatnonzero(j == t)
        cov = np.linalg.inv(draws['Omega'][t]); cov = (cov + cov.T) / 2
        psi[rows] = rng.multivariate_normal(draws['mu'][t], cov, size=len(rows))
    props = psi_to_props(psi, left_mask, parent_mask)
    depth = np.broadcast_to(np.asarray(depth), (n,))
    return np.stack([rng.multinomial(int(d), q) for d, q in zip(depth, props)])

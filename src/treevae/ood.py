"""
treevae/ood.py — MrVI's out-of-distribution admissibility filter, Eq. (6).

MrVI (Boyeau et al. 2024) filters out-of-distribution cell-sample pairs before
its DE / counterfactual analysis: a sample that contains no cells of a given
type should not be asked "what would this cell look like in that sample?".  It
scores every (cell, sample) pair by

    A_s(u) = log p_s(u),      p_s = a density fitted to the u of cells from s

and keeps the pair when ``A_s(u) > tau_s``, with ``tau_s`` the 5% quantile of
the REFERENCE scores ``{A_s(u_n) : s_n = s}`` -- the in-sample observations
scored under their own sample's density, each excluding itself.

The microbiome translation is one level up: "cell" is an observation (a stool
sample) and "sample" is the modelled covariate s_n = the study/sequencing
batch.  So ``A_b(u_n)`` asks how plausible observation n's batch-corrected
latent is under the u-distribution that batch b actually occupies, and the
filter has two distinct uses:

  * TRAINING (``admissible_own_batch``) -- drop observations that are outliers
    inside their OWN batch.  Roughly the bottom 5% of each batch by
    construction.
  * GENERATION (``admissible_pairs``) -- the faithful MrVI use.  A counterfactual
    "what would this composition look like in batch b" is only meaningful where
    batch b has support; ``generate(batch_id=b)`` currently draws u ~ N(0, I)
    and pushes every draw through b regardless.

**Leave-one-out is approximated by K-fold cross-fitting.**  The paper excludes
the cell itself when computing its own reference score; doing that exactly would
mean refitting the density N times per batch.  Fitting on K-1 folds and scoring
the held-out fold gives the same "never scored under a density that saw me"
guarantee at K fits instead of N.  ``n_folds=None`` recovers the cheap
fit-once-score-everything behaviour, which biases tau UPWARD (members score too
well) and therefore filters slightly harder.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

#: MrVI's own default quantile for tau_s.
DEFAULT_QUANTILE = 0.05
#: Components in the per-batch Gaussian mixture. MrVI fits a mixture rather than
#: a single Gaussian because a sample's cells are multi-modal (several cell
#: types); a batch's stool samples are milder, so the default is small.
DEFAULT_COMPONENTS = 2
#: A batch needs enough rows to fit `n_components` covariances at all.
MIN_ROWS_PER_COMPONENT = 10


def _fit_density(U: np.ndarray, n_components: int, seed: int):
    """Gaussian mixture over one batch's latents, with the component count
    reduced (down to a single full-covariance Gaussian) when the batch is too
    small to support it.  Returns an object with ``score_samples``."""
    from sklearn.mixture import GaussianMixture

    k = max(1, min(int(n_components), U.shape[0] // MIN_ROWS_PER_COMPONENT))
    # covariance_type="full" matters: the whole point is the SHAPE of the region
    # a batch occupies in u-space, and a diagonal fit would call an off-axis
    # direction admissible purely because its marginals are.
    gm = GaussianMixture(n_components=k, covariance_type="full",
                         reg_covar=1e-4, random_state=seed, max_iter=200)
    gm.fit(U)
    return gm


def admissibility_scores(u, b, n_batches: int, *,
                         quantile: float = DEFAULT_QUANTILE,
                         n_components: int = DEFAULT_COMPONENTS,
                         n_folds: int | None = 5,
                         seed: int = 0):
    """MrVI Eq. (6) for every (observation, batch) pair.

    Parameters
    ----------
    u : (N, L) array-like — the BATCH-CORRECTED latent (posterior mean of u).
    b : (N,)  array-like of int batch codes.

    Returns
    -------
    scores : (N, n_batches) float — ``A_s(u_n)``, log density of u_n under
             batch s's fitted density.  Columns for batches with too few rows
             to fit are +inf (never filtered).
    tau    : (n_batches,) float — the ``quantile`` quantile of batch s's own
             cross-fitted reference scores.
    """
    u = np.asarray(u, dtype=np.float64)
    b = np.asarray(b).astype(int).ravel()
    if u.ndim != 2 or u.shape[0] != b.shape[0]:
        raise ValueError(f"u {u.shape} and b {b.shape} disagree on N")

    N = u.shape[0]
    scores = np.full((N, n_batches), np.inf, dtype=np.float64)
    tau = np.full(n_batches, -np.inf, dtype=np.float64)

    for s in range(n_batches):
        rows = np.flatnonzero(b == s)
        if rows.size < 2 * MIN_ROWS_PER_COMPONENT:
            # Too small to fit anything trustworthy. Leave the column at +inf
            # and tau at -inf, i.e. this batch filters nothing -- silently
            # dropping data because a batch is small is the wrong failure mode.
            log.warning("ood: batch %d has %d rows; skipping its filter", s, rows.size)
            continue
        U = u[rows]
        scores[:, s] = _fit_density(U, n_components, seed).score_samples(u)

        if n_folds and rows.size >= 2 * n_folds:
            # Cross-fitted reference scores: every member is scored under a
            # density fitted WITHOUT it (the paper's "exclude the cell itself").
            rng = np.random.default_rng(seed)
            fold = rng.permutation(rows.size) % int(n_folds)
            ref = np.empty(rows.size, dtype=np.float64)
            for f in range(int(n_folds)):
                held = fold == f
                if held.all() or not held.any():
                    ref[held] = scores[rows[held], s]
                    continue
                ref[held] = _fit_density(U[~held], n_components,
                                         seed).score_samples(U[held])
        else:
            ref = scores[rows, s]
        tau[s] = float(np.quantile(ref, quantile))

    return scores, tau


def admissible_pairs(u, b, n_batches: int, **kw) -> np.ndarray:
    """(N, n_batches) boolean: is observation n admissible for batch s?"""
    scores, tau = admissibility_scores(u, b, n_batches, **kw)
    return scores > tau[None, :]


def admissible_own_batch(u, b, n_batches: int, **kw) -> np.ndarray:
    """(N,) boolean: is observation n admissible under its OWN batch?

    The training-set filter -- within-batch outlier removal.
    """
    adm = admissible_pairs(u, b, n_batches, **kw)
    b = np.asarray(b).astype(int).ravel()
    return adm[np.arange(adm.shape[0]), b]


def admissible_draws(u_draw, batch_id: int, scorer, tau) -> np.ndarray:
    """(n,) boolean for FRESH prior draws against one target batch.

    ``scorer`` is the fitted density for ``batch_id`` (anything with
    ``score_samples``); ``tau`` its threshold from ``admissibility_scores``.
    """
    return np.asarray(scorer.score_samples(np.asarray(u_draw, dtype=np.float64))) > tau


def fit_batch_densities(u, b, n_batches: int, *,
                        n_components: int = DEFAULT_COMPONENTS, seed: int = 0):
    """The per-batch densities themselves, for scoring draws that are not rows
    of ``u`` (i.e. generation-time rejection sampling)."""
    u = np.asarray(u, dtype=np.float64); b = np.asarray(b).astype(int).ravel()
    out = {}
    for s in range(n_batches):
        rows = np.flatnonzero(b == s)
        if rows.size >= 2 * MIN_ROWS_PER_COMPONENT:
            out[s] = _fit_density(u[rows], n_components, seed)
    return out

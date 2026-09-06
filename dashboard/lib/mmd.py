"""Maximum Mean Discrepancy (MMD²) helpers for the dashboard.

A distribution-level two-sample test that complements the classifier-based
C2ST (see ``lib.c2st``): where C2ST asks "can a trained MLP tell these two
groups apart?", MMD² asks "how far apart are the two distributions in an RBF
kernel embedding?" — the same kernel MMD² already reported by
``experiments/evaluate_suite.py`` (``rbf_mmd2``) and by the project writeup's
Table 3 (real-vs-generated fidelity). Lower MMD² = closer distributions; 0 =
identical. Operates on CLR-transformed proportions (see ``diversity.clr``),
matching evaluate_suite so dashboard numbers line up with the offline suite.

The estimator is the biased V-statistic with a median-heuristic RBF bandwidth
(identical to ``evaluate_suite.rbf_mmd2``), plus a label-permutation test that
turns the raw MMD² into a p-value (H0: the two groups are drawn from the same
distribution). Distances are formed via ``||x||²+||y||²-2x·yᵀ`` (O(n·m) memory)
rather than evaluate_suite's 3-D broadcast, so the dashboard can push a few
hundred samples per group without a multi-hundred-MB temporary.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def available() -> bool:
    """MMD needs only numpy (no scikit-learn), so it is always available —
    mirrors ``lib.c2st.available`` so call sites can gate both the same way."""
    return True


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances (|A| x |B|), clamped non-negative.

    Uses the ``||a||²+||b||²-2a·b`` identity (2-D intermediates) instead of a
    full (n, m, d) broadcast, so memory is O(n·m) not O(n·m·d)."""
    a2 = np.einsum("ij,ij->i", A, A)[:, None]
    b2 = np.einsum("ij,ij->i", B, B)[None, :]
    d2 = a2 + b2 - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def _median_gamma(Z: np.ndarray) -> float:
    """RBF gamma = 1/median(pairwise sq-dist>0) over pooled Z — the same
    median-heuristic bandwidth as ``evaluate_suite.rbf_mmd2``."""
    d2 = _sq_dists(Z, Z)
    pos = d2[d2 > 0]
    med = float(np.median(pos)) if pos.size else 1.0
    return 1.0 / (med + 1e-12)


def _mmd2_from_dists(dxx, dyy, dxy, gamma) -> float:
    kxx = np.exp(-gamma * dxx).mean()
    kyy = np.exp(-gamma * dyy).mean()
    kxy = np.exp(-gamma * dxy).mean()
    return float(kxx + kyy - 2.0 * kxy)


def rbf_mmd2(X: np.ndarray, Y: np.ndarray, gamma: float | None = None) -> float:
    """Biased RBF MMD² between feature sets ``X`` and ``Y`` (median-heuristic
    bandwidth unless ``gamma`` is given). Identical value to
    ``evaluate_suite.rbf_mmd2``; supplied ``gamma`` is used by the permutation
    test so every shuffle shares the observed pooling's bandwidth."""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    if gamma is None:
        gamma = _median_gamma(np.vstack([X, Y]))
    return _mmd2_from_dists(_sq_dists(X, X), _sq_dists(Y, Y), _sq_dists(X, Y), gamma)


def _subsample(X: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    if cap and len(X) > cap:
        return X[rng.choice(len(X), cap, replace=False)]
    return X


def mmd2_test(X: np.ndarray, Y: np.ndarray, n_perm: int = 200, seed: int = 0,
              cap: int = 400) -> dict:
    """RBF MMD² between two groups plus a label-permutation p-value.

    Both groups are first subsampled to at most ``cap`` rows (keeps the O(n·m)
    kernel affordable). The bandwidth is fixed once from the pooled observed
    data, then ``n_perm`` random relabelings of the pooled rows give a null
    distribution of MMD² values; ``p = (1 + #{perm >= observed}) / (1 + n_perm)``
    (the standard +1 smoothing, so p is never exactly 0). Returns the observed
    MMD², the p-value, and the null mean for context."""
    rng = np.random.default_rng(seed)
    X = _subsample(np.asarray(X, float), cap, rng)
    Y = _subsample(np.asarray(Y, float), cap, rng)
    nx = len(X)
    Z = np.vstack([X, Y])
    gamma = _median_gamma(Z)
    dZZ = _sq_dists(Z, Z)                                     # reused every permutation
    observed = _mmd2_from_dists(dZZ[:nx, :nx], dZZ[nx:, nx:], dZZ[:nx, nx:], gamma)
    ge = 0
    perm = np.empty(n_perm)
    for i in range(n_perm):
        idx = rng.permutation(len(Z))
        xi, yi = idx[:nx], idx[nx:]
        m = _mmd2_from_dists(dZZ[np.ix_(xi, xi)], dZZ[np.ix_(yi, yi)],
                             dZZ[np.ix_(xi, yi)], gamma)
        perm[i] = m
        ge += int(m >= observed)
    return dict(mmd2=observed, p_value=(1 + ge) / (1 + n_perm),
                null_mean=(float(perm.mean()) if n_perm else float("nan")),
                n_perm=n_perm,
                n_x=nx, n_y=len(Y))


def mmd2_pairwise(groups: dict[str, np.ndarray], n_perm: int = 200, seed: int = 0,
                  cap: int = 400,
                  progress_cb: Callable[[int, int], None] | None = None) -> dict:
    """Pairwise RBF MMD² (+ permutation p-values) across ≥2 groups.

    The MMD analogue of ``c2st.run_c2st_multi``: every unordered pair of groups
    gets its own :func:`mmd2_test`, returning a symmetric MMD² matrix and a
    matching p-value matrix (diagonal 0 / NaN). ``groups`` maps a label to its
    CLR feature matrix; ``progress_cb(pairs_done, n_pairs)`` drives a Streamlit
    progress bar."""
    names = list(groups)
    if len(names) < 2:
        raise ValueError("need >=2 groups")
    K = len(names)
    M = np.zeros((K, K)); P = np.full((K, K), np.nan)
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    for done, (i, j) in enumerate(pairs):
        res = mmd2_test(groups[names[i]], groups[names[j]], n_perm, seed, cap)
        M[i, j] = M[j, i] = res["mmd2"]
        P[i, j] = P[j, i] = res["p_value"]
        if progress_cb is not None:
            progress_cb(done + 1, len(pairs))
    return dict(names=names, mmd2=M, p_value=P, n_perm=n_perm)

"""Diversity + ordination helpers.

Self-contained copies of the metrics used by ``experiments/evaluate_treevae.py``
(``alpha_diversity``, ``bray_curtis_matrix``, ``pcoa``, ``clr``) so the dashboard
does not have to import the heavy experiment module.  These operate on a sample x
taxon matrix of proportions (or counts); for proportions ``richness`` is the
number of non-zero taxa and Shannon/Simpson use the proportions directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def alpha_diversity(P: np.ndarray) -> pd.DataFrame:
    """Per-sample richness, Shannon H, Simpson (1-sum p^2), Pielou evenness."""
    c = np.asarray(P, dtype=float)
    tot = c.sum(1, keepdims=True)
    p = np.divide(c, tot, out=np.zeros_like(c), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(p), 0.0)
    richness = (c > 0).sum(1)
    shannon = -(p * logp).sum(1)
    simpson = 1.0 - (p ** 2).sum(1)
    pielou = np.divide(shannon, np.log(richness),
                       out=np.zeros_like(shannon), where=richness > 1)
    return pd.DataFrame(dict(richness=richness, shannon=shannon,
                             simpson=simpson, pielou=pielou))


def bray_curtis_matrix(P: np.ndarray) -> np.ndarray:
    """Dense Bray-Curtis dissimilarity matrix (N x N). O(N^2 K) memory-heavy."""
    P = np.asarray(P, dtype=float)
    num = np.abs(P[:, None] - P[None]).sum(-1)
    den = (P[:, None] + P[None]).sum(-1) + 1e-12
    return num / den


def pcoa(dist: np.ndarray, k: int = 2):
    """Classical MDS / PCoA. Returns (coords N x k, explained-variance fractions)."""
    n = dist.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (dist ** 2) @ J
    w, V = np.linalg.eigh(B)
    order = np.argsort(w)[::-1]
    idx = order[:k]
    coords = V[:, idx] * np.sqrt(np.clip(w[idx], 0, None))
    pos = np.clip(w[order], 0, None)
    frac = pos[:k] / pos.sum() if pos.sum() > 0 else np.zeros(k)
    return coords, frac


def clr(P, eps: float = 1e-6):
    """Centred log-ratio transform of a proportions matrix."""
    P = np.clip(np.asarray(P, dtype=float), eps, None)
    L = np.log(P)
    return L - L.mean(1, keepdims=True)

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
from scipy.spatial.distance import pdist, squareform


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
    """Dense Bray-Curtis dissimilarity matrix (N x N).

    Computed via ``scipy.spatial.distance.pdist`` so memory is O(N^2), NOT the
    O(N^2 K) of a broadcast ``P[:, None] - P[None]`` — at N≈3600, K=130 that
    intermediate is ~14 GB and OOM-kills the process.
    """
    P = np.asarray(P, dtype=float)
    return squareform(pdist(P, metric="braycurtis"))


def euclidean_matrix(P: np.ndarray) -> np.ndarray:
    """Dense Euclidean distance matrix on the raw proportions (N x N). O(N^2) mem."""
    P = np.asarray(P, dtype=float)
    return squareform(pdist(P, metric="euclidean"))


def aitchison_matrix(P: np.ndarray, pseudo: float = 1e-6) -> np.ndarray:
    """Aitchison distance = Euclidean on the CLR-transformed proportions (N x N).

    A multiplicative-replacement pseudocount keeps the log-ratio finite on zeros
    (same convention as ``experiments/evaluate_suite.py``). O(N^2) memory.
    """
    P = np.asarray(P, dtype=float)
    Pp = (P + pseudo)
    Pp = Pp / Pp.sum(1, keepdims=True)
    C = clr(Pp, eps=pseudo)
    return squareform(pdist(C, metric="euclidean"))


# distance-metric registry used by the Beta-diversity tab.
DISTANCES = {
    "Bray-Curtis": bray_curtis_matrix,
    "Euclidean": euclidean_matrix,
    "Aitchison (CLR-Euclidean)": aitchison_matrix,
}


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


# ── sparsity / zero-structure (mirrors experiments/sparsity_analysis.py) ───────
def taxon_prevalence(C: np.ndarray) -> np.ndarray:
    """Per-taxon detection rate: fraction of samples with count/abundance > 0."""
    return (np.asarray(C) > 0).mean(0)


def sparsity_summary(real: np.ndarray, sets: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per-dataset zero fraction / richness / per-taxon prevalence vs `real`.

    `sets` maps a label (including "real" itself) to a sample x taxon matrix of
    counts or proportions; each is scored against `real`'s per-taxon prevalence.
    """
    prev_real = taxon_prevalence(real)
    rows = []
    for name, C in sets.items():
        C = np.asarray(C)
        pv = taxon_prevalence(C)
        richness = (C > 0).sum(1)
        rows.append(dict(
            dataset=name,
            zero_fraction=float((C == 0).mean()),
            mean_richness=float(richness.mean()),
            median_richness=float(np.median(richness)),
            prevalence_MAE=float(np.abs(pv - prev_real).mean()),
            prevalence_pearson=(float(np.corrcoef(pv, prev_real)[0, 1])
                                if len(pv) > 1 else float("nan")),
        ))
    return pd.DataFrame(rows)

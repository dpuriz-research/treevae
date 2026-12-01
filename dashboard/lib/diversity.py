"""Diversity + ordination helpers.

Self-contained copies of the metrics used by ``experiments/evaluate_treevae.py``
(``alpha_diversity``, ``bray_curtis_matrix``, ``pcoa``, ``clr``) so the dashboard
does not have to import the heavy experiment module.  These operate on a sample x
taxon matrix of proportions (or counts); for proportions ``richness`` is the
number of non-zero taxa and Shannon/Simpson use the proportions directly.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform


def richness(P) -> np.ndarray:
    """Per-sample richness (# non-zero taxa) from a proportions or counts
    matrix — the same quantity ``alpha_diversity`` reports, exposed standalone
    for the richness range filter so callers that don't need the full
    Shannon/Simpson/Pielou DataFrame can skip that work."""
    return (np.asarray(P) > 0).sum(1)


def zero_fraction_per_taxon(C) -> np.ndarray:
    """Per-TAXON zero fraction (# samples reading zero / N), one value per
    column — the orthogonal quantity to ``alpha_diversity``'s per-sample
    ``zero_fraction``. Paired with a per-sample-computed interval across
    replicate draws, this is the LTN paper's Figure 10a ("proportion of zeros
    per OTU"): within-OTU sparsity, not within-sample."""
    return (np.asarray(C) == 0).mean(0)


def alpha_diversity(P: np.ndarray) -> pd.DataFrame:
    """Per-sample richness, Shannon H, Simpson (1-sum p^2), Pielou evenness,
    zero fraction (formerly the Sparsity page's own real-data plot — folded in
    here since it's just 1 - richness/K, a per-sample alpha-diversity-shaped
    quantity like the rest)."""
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
    zero_fraction = (c == 0).mean(1)
    return pd.DataFrame(dict(richness=richness, shannon=shannon,
                             simpson=simpson, pielou=pielou,
                             zero_fraction=zero_fraction))


def bray_curtis_matrix(P: np.ndarray) -> np.ndarray:
    """Dense Bray-Curtis dissimilarity matrix (N x N).

    Computed via ``scipy.spatial.distance.pdist`` so memory is O(N^2), NOT the
    O(N^2 K) of a broadcast ``P[:, None] - P[None]`` — at N≈3600, K=130 that
    intermediate is ~14 GB and OOM-kills the process.
    """
    P = np.asarray(P, dtype=float)
    return squareform(pdist(P, metric="braycurtis"))


def aitchison_matrix(P: np.ndarray, pseudo: float | None = None) -> np.ndarray:
    """Aitchison distance = Euclidean on the CLR-transformed proportions (N x N).

    Zeros are filled by Aitchison's multiplicative simple-replacement: each zero
    becomes a small fraction of the smallest *nonzero* value actually present in
    ``P``, rather than a fixed constant. A fixed eps (the previous default,
    1e-6) can sit well *above* genuine trace abundances — real cMD data has
    nonzero values down to ~4e-7 even after the 15%-prevalence filter — so it
    ends up distorting real small abundances more than it distorts true zeros,
    and inflates the influence of presence/absence over actual differences in
    the CLR-Euclidean distance. O(N^2) memory. Pass ``pseudo`` to override.
    """
    P = np.asarray(P, dtype=float)
    if pseudo is None:
        nz = P[P > 0]
        pseudo = 0.65 * nz.min() if nz.size else 1e-6
    Pp = (P + pseudo)
    Pp = Pp / Pp.sum(1, keepdims=True)
    C = clr(Pp, eps=pseudo)
    return squareform(pdist(C, metric="euclidean"))


# distance-metric registry used by the Beta-diversity tab.
DISTANCES = {
    "Bray-Curtis": bray_curtis_matrix,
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


def umap_embed(dist: np.ndarray, k: int = 2, seed: int = 42,
              n_neighbors: int = 15, min_dist: float = 0.3):
    """UMAP embedding from a precomputed distance matrix (Bray-Curtis/Aitchison —
    same input ``pcoa`` takes). Returns (coords N x k, None); unlike PCoA, UMAP has
    no explained-variance analog. ``n_neighbors`` is clamped below N so small
    per-batch/per-model panels don't error out.
    """
    os.environ.setdefault(
        "NUMBA_CACHE_DIR",
        os.path.join(tempfile.gettempdir(), "genai-dashboard-numba-cache"),
    )
    import umap
    n = dist.shape[0]
    # UMAP's default spectral init calls eigsh for k+1 eigenvectors, which errors
    # out ("k >= N") on the small per-batch/per-model panels (n can be as low as
    # 3); random init sidesteps that path entirely for tiny n.
    init = "spectral" if n > 4 * k else "random"
    reducer = umap.UMAP(n_components=k, n_neighbors=min(n_neighbors, max(2, n - 1)),
                        min_dist=min_dist, metric="precomputed", random_state=seed,
                        init=init)
    return reducer.fit_transform(dist), None


def tsne_embed(dist: np.ndarray, k: int = 2, seed: int = 42, perplexity: float = 30.0):
    """t-SNE embedding from a precomputed distance matrix. Returns (coords N x k,
    None). ``perplexity`` is clamped below N/3 (and >=2) per sklearn's constraint
    that it must be less than the number of samples.
    """
    from sklearn.manifold import TSNE
    n = dist.shape[0]
    perp = min(perplexity, max(2.0, (n - 1) / 3))
    reducer = TSNE(n_components=k, metric="precomputed", init="random",
                   perplexity=perp, random_state=seed)
    return reducer.fit_transform(dist), None


# ordination-method registry used by the Beta-diversity tab, mirroring DISTANCES.
# Each entry maps a distance matrix -> (coords N x k, explained-variance fractions
# or None). UMAP only appears when its (heavy, numba-based) dependency actually
# IMPORTS cleanly — umap-learn is deliberately NOT a hard requirements.txt pin
# (numba lags new Python releases by months and its resolver can back-track to
# ancient, install-incompatible versions rather than fail cleanly, which took
# down the whole app on a cloud host running a brand-new Python). This needs a
# real ``import umap`` probe, not ``importlib.util.find_spec`` — find_spec only
# checks the package is *on disk*, but a stale/partial numba install (e.g. left
# over from a previous deploy's requirements.txt, or a numpy/numba ABI
# mismatch) can be present on disk yet raise ImportError only once its own
# __init__.py actually runs numba's internal version-compat check.
try:
    import umap  # noqa: F401
    _UMAP_OK = True
except Exception:
    _UMAP_OK = False
ORDINATIONS = {"PCoA": pcoa}
if _UMAP_OK:
    ORDINATIONS["UMAP"] = umap_embed
ORDINATIONS["t-SNE"] = tsne_embed


def ordinate(dist: np.ndarray, method: str, k: int = 2):
    """Dispatch to the chosen ordination method (see ``ORDINATIONS``)."""
    return ORDINATIONS[method](dist, k)


def clr(P, eps: float = 1e-6):
    """Centred log-ratio transform of a proportions matrix."""
    P = np.clip(np.asarray(P, dtype=float), eps, None)
    L = np.log(P)
    return L - L.mean(1, keepdims=True)


def ks_pairwise(groups: dict[str, np.ndarray]) -> dict:
    """Pairwise two-sample KS test across >=2 groups of a single alpha-diversity
    metric's values. ``groups`` maps a label to its 1-D array of per-sample
    values (already sliced to that group, like ``mmd.mmd2_pairwise``'s input).
    Returns ``{names, ks, p_value}`` — symmetric (K, K) matrices, same shape
    convention as :func:`lib.mmd.mmd2_pairwise` so both render through the
    same matrix/heatmap UI."""
    from scipy.stats import ks_2samp
    names = list(groups)
    if len(names) < 2:
        raise ValueError("need >=2 groups")
    K = len(names)
    D = np.zeros((K, K))
    P = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(i + 1, K):
            r = ks_2samp(groups[names[i]], groups[names[j]])
            D[i, j] = D[j, i] = r.statistic
            P[i, j] = P[j, i] = r.pvalue
    return dict(names=names, ks=D, p_value=P)


def group_distance_summary(props: np.ndarray, groups: dict[str, np.ndarray],
                           metric: str) -> pd.DataFrame:
    """Within- vs. between-group mean distance for every pair of >=2 groups.

    ``props`` is the pooled proportions matrix for every sample across all
    picked groups; ``groups`` maps a label to a boolean mask into ``props``
    (the ``_pick_groups`` convention — NOT pre-sliced, since the distance
    matrix needs to be computed once over the full pool). Generalises the
    within-real/real<->generated "gap" table already used on the Beta-
    diversity 'Real vs models' tab to arbitrary groups."""
    names = list(groups)
    if len(names) < 2:
        raise ValueError("need >=2 groups")
    D = DISTANCES[metric](np.asarray(props))
    idx = {g: np.flatnonzero(np.asarray(groups[g])) for g in names}

    def _within(g: str) -> float:
        i = idx[g]
        if len(i) < 2:
            return float("nan")
        sub = D[np.ix_(i, i)]
        return float(sub[np.triu_indices(len(i), 1)].mean())

    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            between = float(D[np.ix_(idx[a], idx[b])].mean())
            wa, wb = _within(a), _within(b)
            rows.append({
                "group A": a, "group B": b,
                f"{metric} within A": wa, f"{metric} within B": wb,
                f"{metric} between": between,
                "gap vs avg-within (↓)": abs(between - np.nanmean([wa, wb])),
            })
    return pd.DataFrame(rows)

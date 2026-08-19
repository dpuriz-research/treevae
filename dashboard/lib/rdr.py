"""Relative Density Ratio (RDR) evaluation of generative models.

Implements the RDR metric of Xu, Wei & Ma, "Distributional Evaluation of
Generative Models via Relative Density Ratio" (arXiv 2510.25507), adapted to
this repo's compositional microbiome data.

The relative density ratio compares the REAL density ``p`` to the 50/50 mixture
``m = (p + q) / 2`` of real (``p``) and generated (``q``):

    r(x) = p(x) / m(x) = 2 p(x) / (p(x) + q(x))  ∈  [0, 2].

``r ≈ 1`` everywhere ⇔ ``p == q`` (a perfect generator). Per sample, ``r → 2``
marks regions the generator UNDER-covers (real-only mass) and ``r → 0`` marks
regions it OVER-produces (hallucinated / generated-only mass) — so the histogram
of ``r`` over real vs generated points reveals coverage vs fidelity directly.

The single global summary is the squared Hellinger distance between ``p`` and
the mixture ``m``,

    H²(p, m) = 1 − ½·E_p[ r^{-1/2} ] − ½·E_m[ r^{1/2} ]      (r ≡ p/m),

which is exactly the (negated) RDR estimator objective. It is bounded in
``[0, 1 − 1/√2 ≈ 0.293]``; ``0`` = perfect fit, the upper bound = disjoint
supports.

Following the paper, ``r`` is estimated by a small MLP with a bounded-sigmoid
head (output in ``(0, 2)``) trained to minimise the Hellinger f-divergence

    L(r) = ½·E_p[ r^{-1/2} ] + ½·E_m[ r^{1/2} ],

whose minimiser is the true ``r = p/m``. We operate on CLR-transformed
proportions (this repo's standing analogue of the paper's logistic-tree
transform; see :func:`lib.diversity.clr`) and cross-fit over folds so every
sample carries an out-of-sample ``r(x)`` for honest histograms and per-batch
summaries.

The mixture ``m`` is realised as the pooled real ∪ generated samples: with
``|real| ≈ |generated|`` per batch (``models.gen_pooled`` matches the real
per-batch counts) that pool is a 50/50 draw from ``p`` and ``q``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
except Exception:                                                # pragma: no cover
    torch = None
    nn = None

# H²(p, m) upper bound = 1 − 1/√2 (disjoint supports); the natural y-axis cap and
# the reference against which a global-Hellinger number is read.
MAX_HELLINGER2 = 1.0 - 1.0 / np.sqrt(2.0)                         # ≈ 0.2929

WEIGHTINGS = ("Per-sample (size-weighted)", "Equal per batch", "Inverse batch size")

_R_MIN, _R_MAX = 0.02, 2.0                # clamp r before the r^{-1/2} term
_VAL_FRAC, _PATIENCE = 0.15, 30           # early-stopping split / patience


def available() -> bool:
    return torch is not None


def adaptive_arch(n_features: int | None = None,
                  n_samples: int | None = None) -> dict:
    """Suggest an MLP architecture scaled to the CURRENT comparison's shape.

    Width tracks the CLR feature dimension (``n_features`` ≈ K taxa: ~130 for
    cMD, ~61 for HMC); depth and regularisation track the pooled real+generated
    sample count (``n_samples``). The ratio net is deliberately small — the
    paper uses a 3–4 layer MLP even for its 614-dim species inputs — so this
    stays a few hidden layers rather than the wide stacks the C2ST classifier
    uses. All fields are overridable in the UI.
    """
    f = max(1, int(n_features)) if n_features else 130
    n = max(1, int(n_samples)) if n_samples else 2_000
    # nearest power of two to 2·K, held to [64, 512]
    width = int(np.clip(2 ** int(round(np.log2(max(32, 2 * f)))), 64, 512))
    # Depth stays shallow and weight decay stays moderate on purpose: with
    # early stopping the ratio net must resist memorising which exact points are
    # real vs generated (that pushes held-out r away from the true ratio), so a
    # small regularised MLP generalises the density ratio far better than a wide
    # deep one. ``epochs`` is only an upper bound — training early-stops on a
    # held-out split of the Hellinger objective.
    if n < 400:
        hidden, wd = (width // 2, width // 2), 3e-3
    elif n < 1_500:
        hidden, wd = (width, width), 1e-3
    else:
        hidden, wd = (width, width, width), 5e-4
    return dict(hidden=tuple(int(h) for h in hidden), alpha_head=1.0,
                epochs=500, lr=1e-3, weight_decay=float(wd))


if nn is not None:
    class _RatioMLP(nn.Module):
        """MLP with a bounded-sigmoid head: output ``r(x) = 2·σ(α·h) ∈ (0, 2)``.

        α (``alpha_head``) tempers the head: small α (the paper uses 0.1 for its
        614-dim inputs) keeps the ratio gentle and the training stable on
        higher-dimensional inputs; α=1 is fine for the lower-dimensional CLR taxa
        vectors here.
        """

        def __init__(self, in_dim: int, hidden: tuple[int, ...],
                     alpha_head: float = 1.0):
            super().__init__()
            self.alpha = float(alpha_head)
            layers: list[nn.Module] = []
            d = in_dim
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            layers.append(nn.Linear(d, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            h = self.net(x).squeeze(-1)
            return 2.0 * torch.sigmoid(self.alpha * h)


def _hellinger_loss(model, tp, tm):
    """L(r) = ½·E_p[r^{-1/2}] + ½·E_m[r^{1/2}] on standardised tensors; minimiser
    is r = p/m."""
    rp = model(tp).clamp(_R_MIN, _R_MAX)
    rm = model(tm).clamp(_R_MIN, _R_MAX)
    return 0.5 * rp.rsqrt().mean() + 0.5 * rm.sqrt().mean()


def _train_ratio(Xp: np.ndarray, Xm: np.ndarray, arch: dict,
                 seed: int) -> "torch.nn.Module":
    """Fit ``r = p/m`` by minimising the Hellinger f-divergence objective on
    real samples ``Xp`` (∼p) and mixture samples ``Xm`` (∼m). Full-batch Adam
    with early stopping on a held-out split of the same objective — essential so
    the net generalises the density ratio rather than memorising which exact
    training points are real vs generated.

    Features are standardised with the mixture's statistics; the fitted mean/std
    are stashed on the returned module so :func:`_predict_r` applies the same
    transform to held-out points.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(int(seed))
    mu = Xm.mean(0, keepdims=True)
    sd = Xm.std(0, keepdims=True) + 1e-6

    def _t(A):
        return torch.tensor((A - mu) / sd, dtype=torch.float32)

    n_pv = max(1, int(len(Xp) * _VAL_FRAC))
    n_mv = max(1, int(len(Xm) * _VAL_FRAC))
    pi, mi = rng.permutation(len(Xp)), rng.permutation(len(Xm))
    tp_tr, tp_va = _t(Xp[pi[n_pv:]]), _t(Xp[pi[:n_pv]])
    tm_tr, tm_va = _t(Xm[mi[n_mv:]]), _t(Xm[mi[:n_mv]])

    model = _RatioMLP(Xp.shape[1], arch["hidden"], arch.get("alpha_head", 1.0))
    opt = torch.optim.Adam(model.parameters(), lr=arch.get("lr", 1e-3),
                           weight_decay=arch.get("weight_decay", 0.0))
    best, best_state, bad = float("inf"), None, 0
    for _ in range(int(arch.get("epochs", 500))):
        model.train()
        opt.zero_grad()
        _hellinger_loss(model, tp_tr, tm_tr).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(_hellinger_loss(model, tp_va, tm_va))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= _PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    model._mu = mu                                               # type: ignore[attr-defined]
    model._sd = sd                                               # type: ignore[attr-defined]
    return model


def _predict_r(model, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0)
    t = torch.tensor((X - model._mu) / model._sd, dtype=torch.float32)
    with torch.no_grad():
        r = model(t).clamp(_R_MIN, _R_MAX).cpu().numpy()
    return r


def _hellinger2(r_real: np.ndarray, r_mix: np.ndarray) -> float:
    """H²(p, m) = 1 − ½·mean_real(r^{-1/2}) − ½·mean_mix(r^{1/2}); clamped to
    ``[0, MAX_HELLINGER2]``. ``r_mix`` is ``r`` evaluated on the pooled real ∪
    generated (mixture) samples."""
    if len(r_real) == 0 or len(r_mix) == 0:
        return float("nan")
    bc = 0.5 * np.mean(r_real ** -0.5) + 0.5 * np.mean(r_mix ** 0.5)
    return float(np.clip(1.0 - bc, 0.0, MAX_HELLINGER2))


def run_rdr(real_X: np.ndarray, gen_X: np.ndarray,
            real_batches: np.ndarray, gen_batches: np.ndarray,
            arch: dict, seed: int = 0, n_folds: int = 3,
            progress_cb: Callable[[int, int], None] | None = None) -> dict:
    """Estimate the RDR ``r(x)`` and its Hellinger summaries for one generator.

    ``real_X`` / ``gen_X`` are CLR feature matrices of the real and generated
    cohorts; ``real_batches`` / ``gen_batches`` are matching per-sample batch
    labels (from ``models.real_pooled`` / ``models.gen_batch_labels``). ``r`` is
    obtained out-of-sample by ``n_folds`` cross-fitting: real and generated rows
    are each split into folds, a ratio net is trained on the pooled training real
    (∼p) and training real ∪ training gen (∼m), and ``r`` is predicted on the
    held-out real and gen rows.

    Returns per-sample ``r`` for real and generated points, the pooled global
    ``H²(p, m)``, and a per-batch table (batch, n_real, n_gen, mean_r, mean
    ``|r−1|``, ``H²``) from which :func:`weighted_aggregate` forms the batch-
    weighted final scalars.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for RDR (pip install torch)")
    real_X = np.asarray(real_X, dtype=float)
    gen_X = np.asarray(gen_X, dtype=float)
    real_batches = np.asarray(real_batches)
    gen_batches = np.asarray(gen_batches)
    n_r, n_g = len(real_X), len(gen_X)
    if n_r < 2 * n_folds or n_g < 2 * n_folds:
        raise ValueError(
            f"need ≥{2 * n_folds} real and generated samples for {n_folds}-fold "
            f"cross-fitting (have {n_r} real, {n_g} generated)")

    rng = np.random.default_rng(seed)
    fold_r = rng.integers(0, n_folds, size=n_r)
    fold_g = rng.integers(0, n_folds, size=n_g)
    r_real = np.full(n_r, np.nan)
    r_gen = np.full(n_g, np.nan)
    for k in range(n_folds):
        tr_r, te_r = np.where(fold_r != k)[0], np.where(fold_r == k)[0]
        tr_g, te_g = np.where(fold_g != k)[0], np.where(fold_g == k)[0]
        if len(tr_r) == 0 or len(te_r) == 0:
            continue
        Xp = real_X[tr_r]
        Xm = np.vstack([real_X[tr_r], gen_X[tr_g]]) if len(tr_g) else real_X[tr_r]
        model = _train_ratio(Xp, Xm, arch, seed + k)
        r_real[te_r] = _predict_r(model, real_X[te_r])
        if len(te_g):
            r_gen[te_g] = _predict_r(model, gen_X[te_g])
        if progress_cb is not None:
            progress_cb(k + 1, n_folds)

    # any rows a degenerate fold left unscored fall back to the neutral r = 1
    r_real = np.where(np.isnan(r_real), 1.0, r_real)
    r_gen = np.where(np.isnan(r_gen), 1.0, r_gen)
    r_mix = np.concatenate([r_real, r_gen])

    rows = []
    for b in pd.unique(real_batches):
        rr = r_real[real_batches == b]
        rg = r_gen[gen_batches == b] if len(gen_batches) else np.zeros(0)
        rm = np.concatenate([rr, rg])
        rows.append(dict(
            batch=str(b), n_real=int(len(rr)), n_gen=int(len(rg)),
            mean_r=float(np.mean(rr)) if len(rr) else float("nan"),
            mean_abs_dev=float(np.mean(np.abs(rr - 1.0))) if len(rr) else float("nan"),
            hellinger2=_hellinger2(rr, rm)))
    per_batch = pd.DataFrame(rows).sort_values("hellinger2", ascending=False,
                                               ignore_index=True)
    return dict(
        r_real=r_real, r_gen=r_gen,
        real_batches=real_batches, gen_batches=gen_batches,
        global_hellinger2=_hellinger2(r_real, r_mix),
        pooled_mean_r=float(np.mean(r_real)),
        pooled_mean_abs_dev=float(np.mean(np.abs(r_real - 1.0))),
        per_batch=per_batch, max_hellinger2=MAX_HELLINGER2)


def _weights(per_batch: pd.DataFrame, weighting: str) -> np.ndarray:
    n = per_batch["n_real"].to_numpy(dtype=float)
    if weighting == "Equal per batch":
        w = np.ones_like(n)
    elif weighting == "Inverse batch size":
        w = np.divide(1.0, n, out=np.zeros_like(n), where=n > 0)
    else:                                                    # per-sample / size
        w = n
    return w


def weighted_aggregate(per_batch: pd.DataFrame, weighting: str) -> dict:
    """Batch-weighted final RDR / Hellinger scalars from a per-batch table.

    ``weighting`` (one of :data:`WEIGHTINGS`) sets how batches combine:
    per-sample (size) weighting reproduces the pooled numbers (big studies
    dominate); "Equal per batch" is a macro-average that treats every study the
    same; "Inverse batch size" up-weights small studies. NaN-batch rows (a batch
    with no real points) are dropped before weighting.
    """
    df = per_batch.dropna(subset=["hellinger2", "mean_r", "mean_abs_dev"])
    if df.empty:
        return dict(final_hellinger2=float("nan"), final_mean_r=float("nan"),
                    final_mean_abs_dev=float("nan"), weighting=weighting)
    w = _weights(df, weighting)
    tot = w.sum()
    if tot <= 0:
        w = np.ones(len(df)); tot = float(len(df))

    def _agg(col):
        return float(np.sum(w * df[col].to_numpy(dtype=float)) / tot)

    return dict(final_hellinger2=_agg("hellinger2"), final_mean_r=_agg("mean_r"),
                final_mean_abs_dev=_agg("mean_abs_dev"), weighting=weighting)

"""Offline fidelity metrics used by RCC zoo scoring.

The dashboard has interactive MMD/RDR helpers, but ``sync_to_rcc.sh`` excludes
``dashboard/``.  This module keeps the batch-job metric path self-contained in
``src/treevae`` while matching the dashboard estimators closely:

* CLR-space biased RBF MMD² with the median bandwidth heuristic.
* RDR relative-density-ratio Hellinger² with cross-fit ratio-net predictions.
* Equal-per-batch aggregation for the headline zoo numbers.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - import-time optionality for docs tooling
    torch = None
    nn = None

MAX_HELLINGER2 = 1.0 - 1.0 / np.sqrt(2.0)
EQUAL_BATCH = "Equal per batch"
PER_SAMPLE = "Per-sample (size-weighted)"

_R_MIN, _R_MAX = 0.02, 2.0
_VAL_FRAC, _PATIENCE = 0.15, 30


def counts_to_props(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)


#: Default zero-replacement value for :func:`clr`. 1e-6 is what every metric on
#: disk was scored with, so it stays the default -- changing it moves every
#: number in every metrics.json, CLAUDE.md and the thesis at once.
#:
#: It is, however, BELOW THE DETECTION LIMIT. At count_depth=100_000 the smallest
#: relative abundance a sample CAN carry is 1e-5 (one read), so eps=1e-6 places a
#: structural zero a full decade under anything observable and manufactures a
#: CLR spike at log(1e-6) that occurs in no real composition. Measured effect of
#: moving to 1e-5 with multiplicative replacement (combined4, K=149, 58.5% zeros):
#: the model RANKING is unchanged, but DTM goes 0.0025 -> 0.0284 and LTN+kappa
#: 0.0402 -> 0.0490, i.e. part of the conjugate family's apparent margin lives in
#: a region of the simplex no sample occupies. On a low-zero cohort (K=13, 13.5%
#: zeros) nothing moves at all.
CLR_EPS = 1e-6


def clr(P: np.ndarray, eps: float = CLR_EPS,
        zero_replace: str = "clip") -> np.ndarray:
    """Centred log-ratio, with zeros handled by ``zero_replace``.

    ``"clip"`` (default, and what every scored run on disk used) lower-bounds
    every part at ``eps``. Simple, but it does not preserve closure and it treats
    a genuine ``eps``-sized part and a structural zero identically.

    ``"multiplicative"`` is the standard compositional treatment: replace zeros
    by ``eps`` and rescale the observed parts by ``(1 - n_zero*eps)`` so the row
    still sums to 1. Pair it with ``eps=1e-5`` (one read at count_depth=1e5) to
    put structural zeros just below detection rather than a decade under it --
    see :data:`CLR_EPS` for what that does to the numbers.
    """
    P = np.asarray(P, dtype=float)
    if zero_replace == "clip":
        return _clr_of(np.clip(P, eps, None))
    if zero_replace != "multiplicative":
        raise ValueError(f"zero_replace must be clip|multiplicative, got {zero_replace!r}")
    tot = P.sum(1, keepdims=True)
    P = np.divide(P, tot, out=np.zeros_like(P), where=tot > 0)
    Z = P <= 0
    n_zero = Z.sum(1, keepdims=True)
    if not (n_zero * eps < 1).all():
        raise ValueError(f"eps={eps} too large: a row has {int(n_zero.max())} zeros")
    return _clr_of(np.where(Z, eps, P * (1.0 - n_zero * eps)))


def _clr_of(P: np.ndarray) -> np.ndarray:
    L = np.log(P)
    return L - L.mean(1, keepdims=True)


def effective_rank(X: np.ndarray) -> float:
    """Participation ratio of the CLR PCA spectrum, (sum lambda)^2 / sum(lambda^2).

    The dispersion diagnostic used throughout this project's mechanism story
    (Sec. gate-results / the latent_dim sweep): a generator whose cloud is
    lower-rank than real data is under-dispersed however well it matches
    per-taxon marginals. Needs at least 2 rows; returns NaN below that, since a
    single-sample "batch" has no meaningful spectrum -- callers computing this
    per batch should expect NaN on any batch under the sample-size floor.
    """
    X = np.asarray(X, dtype=float)
    if len(X) < 2:
        return float("nan")
    Xc = X - X.mean(0, keepdims=True)
    lam = np.linalg.svd(Xc, compute_uv=False) ** 2
    tot = lam.sum()
    return float(tot ** 2 / (lam ** 2).sum()) if tot > 0 else float("nan")


def alpha_diversity(P: np.ndarray) -> pd.DataFrame:
    """Per-sample richness, Shannon H, Simpson (1 - sum p^2), Pielou evenness.

    Self-contained copy of dashboard.lib.diversity.alpha_diversity's core (minus
    zero_fraction, redundant with richness here) so score_zoo/score_one can
    report per-batch diversity without importing the dashboard package on a
    cluster node.
    """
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


def per_batch_diversity(real_X: np.ndarray, gen_X: np.ndarray,
                        real_props: np.ndarray, gen_props: np.ndarray,
                        real_batches: np.ndarray, gen_batches: np.ndarray
                        ) -> pd.DataFrame:
    """Per-batch real-vs-generated diversity/dispersion table -- the "all
    meaningful measures" layer beyond h2/MMD2: richness, Shannon, Simpson
    (mean real vs mean generated), CLR standard deviation, effective rank, and
    the mean-CLR displacement ||mean(gen_clr) - mean(real_clr)||, which is what
    separates "wrong shape" (rank/richness off) from "right shape, wrong
    location" (displacement large, rank/richness fine) -- the two failure modes
    the zero-inflation-gate mechanism analysis (Sec. gate-results) had to tell
    apart by hand per cohort. One row per batch present in ``real_batches``.
    """
    real_ad = alpha_diversity(real_props)
    gen_ad = alpha_diversity(gen_props)
    rows = []
    for b in pd.unique(real_batches):
        rmask, gmask = real_batches == b, gen_batches == b
        rx, gx = real_X[rmask], gen_X[gmask]
        rmean = rx.mean(0) if len(rx) else np.full(real_X.shape[1], np.nan)
        gmean = gx.mean(0) if len(gx) else np.full(gen_X.shape[1], np.nan)
        rows.append(dict(
            batch=str(b),
            real_richness=float(real_ad.richness[rmask].mean()) if rmask.any() else float("nan"),
            gen_richness=float(gen_ad.richness[gmask].mean()) if gmask.any() else float("nan"),
            real_shannon=float(real_ad.shannon[rmask].mean()) if rmask.any() else float("nan"),
            gen_shannon=float(gen_ad.shannon[gmask].mean()) if gmask.any() else float("nan"),
            real_simpson=float(real_ad.simpson[rmask].mean()) if rmask.any() else float("nan"),
            gen_simpson=float(gen_ad.simpson[gmask].mean()) if gmask.any() else float("nan"),
            real_clr_sd=float(rx.std()) if len(rx) else float("nan"),
            gen_clr_sd=float(gx.std()) if len(gx) else float("nan"),
            real_eff_rank=effective_rank(rx),
            gen_eff_rank=effective_rank(gx),
            mean_clr_displacement=(float(np.linalg.norm(gmean - rmean))
                                   if len(rx) and len(gx) else float("nan")),
        ))
    return pd.DataFrame(rows)


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = np.einsum("ij,ij->i", A, A)[:, None]
    b2 = np.einsum("ij,ij->i", B, B)[None, :]
    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)


def _median_gamma(Z: np.ndarray) -> float:
    d2 = _sq_dists(Z, Z)
    pos = d2[d2 > 0]
    med = float(np.median(pos)) if pos.size else 1.0
    return 1.0 / (med + 1e-12)


def rbf_mmd2(X: np.ndarray, Y: np.ndarray, gamma: float | None = None) -> float:
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if len(X) == 0 or len(Y) == 0:
        return float("nan")
    if gamma is None:
        gamma = _median_gamma(np.vstack([X, Y]))
    kxx = np.exp(-gamma * _sq_dists(X, X)).mean()
    kyy = np.exp(-gamma * _sq_dists(Y, Y)).mean()
    kxy = np.exp(-gamma * _sq_dists(X, Y)).mean()
    return float(kxx + kyy - 2.0 * kxy)


def _subsample_pair(X: np.ndarray, Y: np.ndarray, cap: int | None,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if cap and len(X) > cap:
        X = X[rng.choice(len(X), cap, replace=False)]
    if cap and len(Y) > cap:
        Y = Y[rng.choice(len(Y), cap, replace=False)]
    return X, Y


def per_batch_mmd2(real_X: np.ndarray, gen_X: np.ndarray,
                   real_batches: np.ndarray, gen_batches: np.ndarray,
                   cap: int | None = None, seed: int = 0,
                   gamma: float | None = None,
                   shared_gamma: bool = True) -> pd.DataFrame:
    """One RBF MMD² per batch, for equal-batch macro-averaging.

    ``shared_gamma`` (default, and the correct behaviour) fixes ONE kernel
    bandwidth for every batch, taken from the median heuristic on the pooled real
    sample. Previously gamma was re-derived inside each batch from that batch's
    own points, so every batch was scored under a DIFFERENT kernel: the per-batch
    values were mutually incomparable and their mean was not a divergence in any
    fixed RKHS. Pass ``shared_gamma=False`` to recover the old per-batch
    behaviour, or ``gamma`` to fix it explicitly.
    """
    rng = np.random.default_rng(seed)
    if gamma is None and shared_gamma:
        ref = real_X
        if cap and len(ref) > 2000:      # median heuristic is O(n^2); 2000 is plenty
            ref = ref[rng.choice(len(ref), 2000, replace=False)]
        gamma = _median_gamma(np.asarray(ref, dtype=float))
    rows = []
    for b in pd.unique(real_batches):
        rx = real_X[real_batches == b]
        gx = gen_X[gen_batches == b]
        if len(rx) == 0 or len(gx) == 0:
            mmd = float("nan")
        else:
            xs, ys = _subsample_pair(rx, gx, cap, rng)
            mmd = rbf_mmd2(xs, ys, gamma=gamma)
        rows.append(dict(batch=str(b), n_real=int(len(rx)), n_gen=int(len(gx)),
                         mmd2=mmd))
    out = pd.DataFrame(rows)
    out.attrs["gamma"] = gamma
    return out


def adaptive_rdr_arch(n_features: int | None = None,
                      n_samples: int | None = None) -> dict:
    f = max(1, int(n_features)) if n_features else 130
    n = max(1, int(n_samples)) if n_samples else 2_000
    width = int(np.clip(2 ** int(round(np.log2(max(32, 2 * f)))), 64, 512))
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
    rp = model(tp).clamp(_R_MIN, _R_MAX)
    rm = model(tm).clamp(_R_MIN, _R_MAX)
    return 0.5 * rp.rsqrt().mean() + 0.5 * rm.sqrt().mean()


def _train_ratio(Xp: np.ndarray, Xm: np.ndarray, arch: dict, seed: int):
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
    model._mu = mu  # type: ignore[attr-defined]
    model._sd = sd  # type: ignore[attr-defined]
    return model


def _predict_r(model, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.zeros(0)
    t = torch.tensor((X - model._mu) / model._sd, dtype=torch.float32)
    with torch.no_grad():
        return model(t).clamp(_R_MIN, _R_MAX).cpu().numpy()


def _hellinger2(r_real: np.ndarray, r_mix: np.ndarray) -> float:
    if len(r_real) == 0 or len(r_mix) == 0:
        return float("nan")
    bc = 0.5 * np.mean(r_real ** -0.5) + 0.5 * np.mean(r_mix ** 0.5)
    return float(np.clip(1.0 - bc, 0.0, MAX_HELLINGER2))


def run_rdr(real_X: np.ndarray, gen_X: np.ndarray,
            real_batches: np.ndarray, gen_batches: np.ndarray,
            arch: dict, seed: int = 0, n_folds: int = 3,
            progress_cb: Callable[[int, int], None] | None = None) -> dict:
    if torch is None:
        raise RuntimeError("PyTorch is required for RDR")
    real_X = np.asarray(real_X, dtype=float)
    gen_X = np.asarray(gen_X, dtype=float)
    real_batches = np.asarray(real_batches)
    gen_batches = np.asarray(gen_batches)
    n_r, n_g = len(real_X), len(gen_X)
    if n_r < 2 * n_folds or n_g < 2 * n_folds:
        raise ValueError(
            f"need >= {2 * n_folds} real and generated samples for {n_folds}-fold RDR")

    rng = np.random.default_rng(seed)
    # BALANCED folds via a permutation, not iid draws. With
    # rng.integers(0, n_folds, n) a fold can come out empty; that fold was then
    # skipped, its rows left NaN, and the NaNs imputed as r=1.0 below -- which is
    # exactly the value meaning "p == m", i.e. silently scoring the unscored rows
    # as a PERFECT match and biasing H^2 downward.
    fold_r = np.arange(n_r) % n_folds
    fold_g = np.arange(n_g) % n_folds
    fold_r = fold_r[rng.permutation(n_r)]
    fold_g = fold_g[rng.permutation(n_g)]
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

    r_real = np.where(np.isnan(r_real), 1.0, r_real)
    r_gen = np.where(np.isnan(r_gen), 1.0, r_gen)
    r_mix = np.concatenate([r_real, r_gen])

    rows = []
    for b in pd.unique(real_batches):
        rr = r_real[real_batches == b]
        rg = r_gen[gen_batches == b] if len(gen_batches) else np.zeros(0)
        rm = np.concatenate([rr, rg])
        rows.append(dict(batch=str(b), n_real=int(len(rr)), n_gen=int(len(rg)),
                         mean_r=float(np.mean(rr)) if len(rr) else float("nan"),
                         mean_abs_dev=float(np.mean(np.abs(rr - 1.0))) if len(rr) else float("nan"),
                         hellinger2=_hellinger2(rr, rm)))
    per_batch = pd.DataFrame(rows).sort_values("hellinger2", ascending=False,
                                               ignore_index=True)
    return dict(r_real=r_real, r_gen=r_gen, real_batches=real_batches,
                gen_batches=gen_batches,
                global_hellinger2=_hellinger2(r_real, r_mix),
                pooled_mean_r=float(np.mean(r_real)),
                pooled_mean_abs_dev=float(np.mean(np.abs(r_real - 1.0))),
                per_batch=per_batch,
                max_hellinger2=MAX_HELLINGER2)


def weighted_aggregate(per_batch: pd.DataFrame, weighting: str = EQUAL_BATCH) -> dict:
    df = per_batch.dropna(subset=["hellinger2", "mean_r", "mean_abs_dev"])
    if df.empty:
        return dict(final_hellinger2=float("nan"), final_mean_r=float("nan"),
                    final_mean_abs_dev=float("nan"), weighting=weighting)
    n = df["n_real"].to_numpy(dtype=float)
    w = n if weighting == PER_SAMPLE else np.ones_like(n)
    tot = w.sum()
    if tot <= 0:
        w = np.ones(len(df))
        tot = float(len(df))

    def _agg(col):
        return float(np.sum(w * df[col].to_numpy(dtype=float)) / tot)

    return dict(final_hellinger2=_agg("hellinger2"),
                final_mean_r=_agg("mean_r"),
                final_mean_abs_dev=_agg("mean_abs_dev"),
                weighting=weighting)


# ── batch-weighting schemes ──────────────────────────────────────────────────
#: Every headline number in this project is an average of a PER-BATCH statistic,
#: and the choice of batch weights is a real modelling decision that the single
#: default hides. The cohorts make this concrete: disease_nonnewborn study sizes
#: run 50 -> ~1,100, and hmc_qc spans 213 batches, so "equal per batch" and
#: "per sample" are answering different questions:
#:
#:   equal      every batch counts once. Answers "how well does the model do on
#:              a typical STUDY?" -- a 50-sample study weighs as much as a
#:              1,100-sample one. This is the historical default and is the
#:              right frame for a batch-conditional generator, since each batch
#:              is a separate conditioning target the model must get right.
#:              Its risk: small batches have noisy per-batch statistics, so it
#:              imports their variance at full strength.
#:   per_sample every SAMPLE counts once (w = n). Answers "how well does the
#:              model do on a typical SAMPLE?" Large studies dominate, which is
#:              what you want if the cohort is the estimand -- but it can hide
#:              total failure on many small batches behind success on one big one.
#:   sqrt_n     w = sqrt(n). The standard compromise: for a batch statistic whose
#:              standard error scales as 1/sqrt(n), this is inverse-SE weighting,
#:              so it damps small-batch noise without letting the largest study
#:              take over. Between the two extremes by construction.
#:   log_n      w = log(1 + n). A gentler tilt toward larger batches than sqrt_n;
#:              useful when batch sizes span orders of magnitude (hmc_qc).
#:
#: Report the SPREAD across schemes, not one number. A ranking that survives all
#: four is robust to the weighting choice; one that flips is telling you the
#: result is carried by either a few large batches or a tail of small ones, and
#: that is a finding rather than a nuisance.
#: `inv_n` (w = 1/n) is the deliberate SMALL-BATCH STRESS weighting and the
#: mirror image of per_sample. Note what it is NOT: inverse-VARIANCE weighting,
#: which for a batch mean scales as 1/var ∝ n and is therefore `per_sample`
#: (with `sqrt_n` the inverse-SE compromise). 1/n instead maximally up-weights
#: the batches with the LEAST data -- exactly the levels where the u→z
#: conditioner has fewest samples to learn its per-level context tokens from,
#: and where a batch-conditional generator is most likely to fail quietly.
#: Reading equal / per_sample / inv_n together brackets the answer: per_sample
#: is the best case (big studies carry it), inv_n the worst case (small studies
#: carry it), and equal sits between. A model whose ranking holds across all
#: three is not relying on batch size; one that only wins under per_sample is
#: succeeding on the large studies and failing on the tail.
BATCH_WEIGHTINGS = {
    "equal":      lambda n: np.ones_like(n),
    "per_sample": lambda n: n,
    "inv_n":      lambda n: 1.0 / np.maximum(n, 1.0),
    "sqrt_n":     lambda n: np.sqrt(n),
    "log_n":      lambda n: np.log1p(n),
}

#: Columns in metrics_per_batch.csv aggregated under every scheme. Both headline
#: fidelity metrics are included: RDR's squared Hellinger (bounded, saturates at
#: MAX_HELLINGER2) and MMD^2 (unbounded kernel two-sample). They fail
#: differently, so a claim should be checked on both -- see docs/plot_*.py.
AGG_COLUMNS = ("hellinger2", "mmd2", "mean_r", "mean_abs_dev")


def aggregate_all_weightings(per_batch: pd.DataFrame,
                             columns=AGG_COLUMNS,
                             weightings=None) -> dict:
    """Aggregate each per-batch column under every weighting scheme.

    Returns a flat dict keyed ``{column}_w_{scheme}`` (e.g.
    ``hellinger2_w_sqrt_n``, ``mmd2_w_per_sample``) plus ``batch_weight_n`` --
    the number of batches that actually contributed, which is what makes a
    suspiciously good score interpretable.

    Weights come from ``n_real`` (real samples in the batch), not ``n_scored``:
    a batch subsampled for tractability should still carry the influence its
    true size earns. NaN rows are dropped PER COLUMN, so a column missing on
    some batches does not silently shrink the others' denominators.
    """
    if weightings is None:
        weightings = BATCH_WEIGHTINGS
    out = {}
    if per_batch is None or len(per_batch) == 0 or "n_real" not in per_batch.columns:
        return out
    out["batch_weight_n"] = int(len(per_batch))
    for col in columns:
        if col not in per_batch.columns:
            continue
        sub = per_batch.dropna(subset=[col, "n_real"])
        if sub.empty:
            continue
        v = sub[col].to_numpy(dtype=float)
        n = sub["n_real"].to_numpy(dtype=float)
        out[f"{col}_n_batches"] = int(len(sub))
        for name, wfn in weightings.items():
            w = np.asarray(wfn(n), dtype=float)
            tot = float(w.sum())
            if not np.isfinite(tot) or tot <= 0:
                w, tot = np.ones(len(sub)), float(len(sub))
            out[f"{col}_w_{name}"] = float(np.sum(w * v) / tot)
    return out

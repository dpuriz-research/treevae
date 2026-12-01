"""Predict withheld HMC reads at fixed encoder u using diagonal LTN branch integration."""
import argparse
import hashlib
import json
import logging
import os
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betaln, expit, gammaln, logsumexp, roots_hermite

from evaluate_cov_frobenius import load_run
from matched_read_prediction import CAP_PER_STUDY


@lru_cache(maxsize=None)
def quadrature(order):
    nodes, weights = roots_hermite(order)
    positive = weights > 0
    nodes, weights = nodes[positive], weights[positive]
    return nodes, np.log(weights) + np.square(nodes)


def log_kernel(x, left, right, mean, variance):
    return (-(x - mean)**2 / (2 * variance) - left * np.logaddexp(0, -x)
            - right * np.logaddexp(0, x))


def integrate(left, right, mean, variance, order, mass_only=False):
    """Log normalizer and log posterior mean left/right fractions at each split."""
    total = left + right
    rad = np.abs(mean) + np.log1p(total * variance) + 2
    lo, hi = mean - rad, mean + rad
    mode = np.clip(np.log((left + .5) / (right + .5)), lo, hi)
    for _ in range(60):
        p, q = expit(mode), expit(-mode)
        delta = (left*q - right*p - (mode - mean)/variance) / (1/variance + total*p*q)
        done = np.abs(delta) < 1e-10 * (1 + np.abs(mode))
        if done.all():
            break
        lo = np.where(delta > 0, mode, lo)
        hi = np.where(delta < 0, mode, hi)
        step = mode + delta
        step = np.where((step > lo) & (step < hi), step, (lo + hi)/2)
        mode = np.where(done, mode, step)
    else:
        raise ArithmeticError("Posterior mode search failed")
    scale = 1 / np.sqrt(1/variance + total*expit(mode)*expit(-mode))
    nodes, weights = quadrature(order)
    x = mode[..., None] + np.sqrt(2)*scale[..., None]*nodes
    log_left = -np.logaddexp(0, -x)
    log_right = -np.logaddexp(0, x)
    lw = (weights - (x-mean[..., None])**2/(2*variance[..., None])
          + left[..., None]*log_left + right[..., None]*log_right)
    norm = logsumexp(lw, axis=-1)
    log_mass = np.where(total == 0, 0, norm + np.log(scale / np.sqrt(np.pi*variance)))
    if mass_only:
        return log_mass
    # Subtracting the common maximum also preserves precision for deep branches.
    lw -= norm[..., None]
    return log_mass, logsumexp(lw + log_left, axis=-1), logsumexp(lw + log_right, axis=-1)


def validation(order):
    cases = [(0, 0, -3., 3.), (0, 80000, 2., 4.), (150000, 0, -4., .9),
             (80, 120, 20., .1), (600000, 400000, .5, 3.), (1, 2, -6., 8.)]
    errors = []
    for l, r, m, v in cases:
        x0 = brentq(lambda x: l*expit(-x) - r*expit(x) - (x-m)/v, -100., 100.)
        h = log_kernel(x0, l, r, m, v)
        s = 1 / np.sqrt(1/v + (l+r)*expit(x0)*expit(-x0))
        def integrand(t):
            x = x0 + s*t
            return np.exp(log_kernel(x, l, r, m, v) - h)
        mass = quad(integrand, -np.inf, np.inf, epsabs=1e-10)[0]
        ratio = quad(lambda t: integrand(t)*expit(x0+s*t), -np.inf, np.inf, epsabs=1e-10)[0]/mass
        ref = h + np.log(mass*s / np.sqrt(2*np.pi*v))
        val, lp, _ = integrate(*map(np.asarray, (l, r, m, v)), order)
        errors.append((abs(float(val)-ref), abs(np.exp(lp)-ratio)))
    maxima = np.max(errors, axis=0)
    if np.any(maxima > [1e-6, 2e-7]):
        raise ArithmeticError(f"Reference integral mismatch {maxima}")
    return dict(reference_cases=len(cases), max_log_normalizer_error=maxima[0],
                max_split_mean_error=maxima[1])


def branch_data(model, observed, target):
    left = model.left_mask.numpy().astype(float)
    right = model.parent_mask.numpy().astype(float) - left
    obs, tgt = observed.numpy().astype(float), target.numpy().astype(float)
    return left, right, obs @ left.T, obs @ right.T, tgt @ left.T, tgt @ right.T


def score(log_branch_mass, log_left, log_right, data, target):
    left, right, _, _, l, r = data
    logp = log_left @ left + log_right @ right
    if np.max(np.abs(logsumexp(logp, axis=1))) > 1e-7:
        raise ArithmeticError("Invalid leaf composition")
    choose = gammaln(l+r+1) - gammaln(l+1) - gammaln(r+1)
    joint = (log_branch_mass + choose).sum(1)
    if np.any(joint > 1e-6):
        raise ArithmeticError("Invalid held-out count probability")
    depth = target.sum(1)
    freq = target / depth[:, None]
    return dict(joint_nll_per_specimen=-joint.mean(), joint_nll_per_read=-(joint/depth).mean(),
                marginal_read_nll=-(freq*logp).sum(1).mean(),
                bray_curtis=.5*np.abs(freq-np.exp(logp)).sum(1).mean())


def beta_prediction(a, b, data, target):
    _, _, lo, ro, lt, rt = data
    a, b = a + lo, b + ro
    return score(betaln(a+lt, b+rt)-betaln(a, b), np.log(a)-np.log(a+b),
                 np.log(b)-np.log(a+b), data, target)


def fit_study_dirichlet(counts):
    """Estimate a Dirichlet from training specimens with a multinomial depth correction."""
    depth = counts.sum(1)
    freq = counts / depth[:, None]
    center = freq.mean(0)
    spread = freq.var(0, ddof=1).sum() / max(1 - np.square(center).sum(), 1e-12)
    sampling_noise = (1 / depth).mean()
    precision = np.clip((1-spread)/max(spread-sampling_noise, 1e-12), .01, 1e4)
    center = (freq.sum(0) + .5/counts.shape[1]) / (len(counts)+.5)
    return precision*center


def arr(x):
    return x.double().numpy()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--order", type=int, default=80)
    p.add_argument("--observed-cap", type=int, help="Thin just the input half to at most this many reads")
    args = p.parse_args()
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "2")))
    check = validation(args.order)
    root = Path(__file__).resolve().parents[1]
    data_root = root / "outputs/decoder_refit" / f"s{args.seed}" / "hmc_qc"
    cache, models, ckpts = OrderedDict(), {}, {}
    opts = SimpleNamespace(tail_temp=1., tail_cutoff=.001, min_batch_n=1, require_holdout=True)
    for name in ("dtm", "ltn_diag"):
        run = data_root / f"hmc_qc_{name}_uzmhattn"
        model, bundle, batches, kind, cfg, test = load_run(run, cache, opts, logging.getLogger())
        if (cfg["holdout"]["seed"] != args.seed or cfg["zero_inflated"] or cfg["sample_mode"] != "iid"
                or kind != {"dtm":"dm_tree", "ltn_diag":"tree"}[name]):
            raise ValueError("Unexpected checkpoint architecture or split")
        if name == "dtm":
            dataset, mask = bundle["dataset"], test
        elif (cfg["psi_cov"] != "diag" or model.psi_dist != "legacy" or
              dataset is not bundle["dataset"] or not np.array_equal(mask, test)):
            raise ValueError("Requires matching test set and diagonal Gaussian node prior")
        ckpts[name] = dict(path=str(run.relative_to(root)),
                           sha256=hashlib.sha256((run/"best_model.pt").read_bytes()).hexdigest())
        models[name] = model
    labels = dataset.b_n.numpy()
    records, sample_hash = [], hashlib.sha256()
    high_order_diff = 0.
    for i, b in enumerate(batches):
        rng = np.random.default_rng([20261122, args.seed, int(b)])
        ids = np.flatnonzero(test & (labels == b))
        rows = np.sort(rng.choice(ids, min(len(ids), CAP_PER_STUDY), replace=False))
        x = dataset.counts[rows]
        if (x < 0).any() or not torch.equal(x, x.round()):
            raise ValueError("Noninteger counts")
        observed = torch.from_numpy(rng.binomial(x.numpy().astype(np.int64), .5)).to(x.dtype)
        target = x - observed
        valid = (target.sum(-1) > 0) & (observed.sum(-1) > 0)
        obs, tgt, study = observed[valid], target[valid], dataset.b_n[rows][valid]
        if not len(tgt):
            raise ValueError(f"No eligible rows in {b}")
        if args.observed_cap is not None:
            if args.observed_cap <= 0:
                raise ValueError("Input cap must be positive")
            thin_rng = np.random.default_rng([20261122, args.seed, int(b), args.observed_cap])
            capped = [thin_rng.multivariate_hypergeometric(row, min(row.sum(), args.observed_cap))
                      for row in obs.numpy().astype(np.int64)]
            obs = torch.as_tensor(np.stack(capped), dtype=obs.dtype)
        sample_hash.update(rows[valid.numpy()].tobytes())
        sample_hash.update(obs.numpy().tobytes())
        y, results = arr(tgt), {}
        for name, model in models.items():
            data = branch_data(model, obs, tgt)
            left, right, lo, ro, lt, rt = data
            h = model._enc_hidden(obs, study)
            z = model._apply_uz(model._posterior_mean(h), study)
            if name == "dtm":
                a, beta, _ = model.decode(z, study)
                results["dtm_conjugate"] = beta_prediction(arr(a), arr(beta), data, y)
                for label, alpha in [("dirichlet_total_one", 1/left.shape[1]),
                                     ("dirichlet_jeffreys", .5)]:
                    results[label] = beta_prediction(alpha*left.sum(1), alpha*right.sum(1), data, y)
                if args.observed_cap is not None:
                    train = dataset.counts[np.flatnonzero(~test & (labels == b))]
                    alpha = fit_study_dirichlet(arr(train))
                    results["study_dirichlet_moments"] = beta_prediction(left@alpha, right@alpha, data, y)
                continue
            mean = arr(model.decode(z, study)[0])
            variance = arr(model.psi_residual._d())
            shift, qlogvar = model.psi_residual.posterior(h)
            qm, qv = mean + arr(shift), np.exp(arr(qlogvar))
            zero = np.zeros_like(lo)
            for label, prior_m, prior_v, l, r in [
                    ("ltn_integrated", mean, variance, lo, ro),
                    ("ltn_amortized", qm, qv, zero, zero)]:
                mass, log_l, log_r = integrate(l, r, prior_m, prior_v, args.order)
                combined = integrate(l+lt, r+rt, prior_m, prior_v, args.order, mass_only=True)
                if i == 0:
                    # Check both the conditional numerator and the denominator on real branches.
                    vcheck = np.broadcast_to(prior_v, prior_m.shape)[:2]
                    for ll, rr, val in [(l,r,mass),(l+lt,r+rt,combined)]:
                        fine = integrate(ll[:2], rr[:2], prior_m[:2], vcheck, 2*args.order, mass_only=True)
                        high_order_diff = max(high_order_diff, np.abs(val[:2]-fine).max())
                    if high_order_diff > 5e-6:
                        raise ArithmeticError(f"Real-branch quadrature failed {high_order_diff}")
                results[label] = score(combined-mass, log_l, log_r, data, y)
        for method, metrics in results.items():
            records.append(dict(study=int(b), n=len(y), method=method, **metrics))
    frame = pd.DataFrame(records)
    metrics = list(metrics.keys())
    if not np.isfinite(frame[metrics].to_numpy()).all() or high_order_diff > 5e-6:
        raise ValueError(f"Nonfinite score or quadrature mismatch {high_order_diff}")
    out = args.out / f"s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out/"per_study.csv", index=False)
    summary = frame.groupby("method")[metrics].mean()
    summary.to_csv(out/"summary.csv")
    receipt = dict(seed=args.seed, checkpoints=ckpts, cohort="hmc_qc", order=args.order,
                   observed_cap=args.observed_cap,
                   max_real_log_mass_diff_on_spot_check=float(high_order_diff), **check,
                   specimens=int(frame[frame.method=="ltn_integrated"].n.sum()), studies=len(batches),
                   split_sha256=sample_hash.hexdigest(), latent="u at encoder mean; apply fitted u-to-z")
    (out/"complete.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()

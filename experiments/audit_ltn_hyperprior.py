#!/usr/bin/env python
"""Independent prior-invariance check for the LTN adaptive-lambda block.

At p=2, sample the graphical-lasso prior exactly by rejecting non-SPD
matrices from its independent exponential/Laplace factors. Scale invariance
makes the SPD acceptance probability independent of lambda, so lambda's
prior remains Gamma(r,s). Compare both update orders from these IID starts.
No microbiome data, sampler-generated reference distribution, or fitted
hyperparameters enter this check.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from treevae import ltn_gibbs as G


def exact_prior(rng, count, shape=4., rate=2.):
    lam = rng.gamma(shape, 1 / rate, count)
    omega = np.empty((count, 2, 2))
    remaining = np.arange(count)
    while len(remaining):
        a, c = rng.exponential(2., (2, len(remaining)))
        b = rng.laplace(0., 1., len(remaining))
        keep = a * c > b * b
        indices = remaining[keep]
        omega[indices, 0, 0] = a[keep] / lam[indices]
        omega[indices, 1, 1] = c[keep] / lam[indices]
        omega[indices, 0, 1] = omega[indices, 1, 0] = b[keep] / lam[indices]
        remaining = remaining[~keep]
    return omega, lam


def run(count=10000, sweeps=10):
    source = np.random.default_rng(20261111)
    omega0, lam0 = exact_prior(source, count)
    names = ['lambda', 'lambda_squared', 'scaled_trace', 'scaled_offdiag_squared']
    def summaries(omega, lam):
        return np.column_stack([lam, lam**2, lam*np.trace(omega, axis1=1, axis2=2),
                                (lam*omega[:, 0, 1])**2])
    reference = summaries(omega0, lam0)
    output = dict(count=count, sweeps=sweeps, prior_shape=4., prior_rate=2., results={})
    for order in ['tau_then_lambda', 'lambda_then_tau']:
        rng = np.random.default_rng(20261112)
        omega, lam = omega0.copy(), lam0.copy()
        tau = np.stack([G.draw_tau(o, l, rng) for o, l in zip(omega, lam)])
        for sweep in range(sweeps):
            for j in range(count):
                omega[j] = G.draw_omega(np.zeros((2, 2)), 0, omega[j], tau[j], lam[j], rng)
                if order == 'tau_then_lambda':
                    tau[j] = G.draw_tau(omega[j], lam[j], rng)
                    lam[j] = G.draw_lambda(omega[j], 4., 2., rng)
                else:
                    lam[j] = G.draw_lambda(omega[j], 4., 2., rng)
                    tau[j] = G.draw_tau(omega[j], lam[j], rng)
        samples = summaries(omega, lam)
        # Replicates are independent; use paired MC standard errors because
        # the two sides start from the same independent reference draws.
        delta = samples - reference
        z = delta.mean(0) / (delta.std(0, ddof=1) / np.sqrt(count))
        output['results'][order] = {
            name: dict(reference=float(reference[:, k].mean()),
                       sampled=float(samples[:, k].mean()), z=float(z[k]))
            for k, name in enumerate(names)}
        print(order, json.dumps(output['results'][order]), flush=True)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=10000)
    parser.add_argument('--sweeps', type=int, default=10)
    parser.add_argument('--out', default='outputs/_audit/ltn_gibbs_verification_20261110/hyperprior_invariance.json')
    args = parser.parse_args()
    result = run(args.count, args.sweeps)
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + '\n')

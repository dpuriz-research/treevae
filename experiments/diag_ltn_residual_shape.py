#!/usr/bin/env python
"""Why LTN's generation fails: shape vs study structure of its output residual.

LTN writes the tree log-odds as phi = mu(z) + eta. Generation draws eta from
one Gaussian N(0, Sigma); training encodes eta per sample. This script asks
what about the encoded eta the Gaussian misses, on TRAINING rows only:

Generation arms (u from the prior and the study map as fitted; only eta varies)
  prior            N(0, Sigma) as fitted
  pooled_gauss     Gaussian moment-matched to the encodings of ALL studies
  pooled_emp       eta drawn from encodings of ALL studies (shared, non-Gaussian)
  study_gauss      Gaussian moment-matched to the target study's encodings
  study_emp        eta drawn from the target study's own encodings
Scored on each study's held-out rows: debiased CLR off-diagonal covariance
error (0 = real, 1 = zero covariance), Bray-Curtis energy, mean richness.

Per-node shape of the encoded eta (posterior means, pooled): skewness, excess
kurtosis, bimodality coefficient, and the Kolmogorov-Smirnov distance from the
prior marginal, next to how often that split is unobserved or one-sided.

    python experiments/diag_ltn_residual_shape.py --run <ltn run> --out <prefix>
"""
import argparse, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as cov
import cov_debiased as cd
from evaluate_paper_metrics import bray_curtis, energy_distance
from treevae.tree import sample_counts

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); torch.set_num_threads(2)
args = argparse.Namespace(tail_temp=1., tail_cutoff=.001, min_batch_n=15, require_holdout=True)
m, bundle, batches, _, cfg, test = cov.load_run(ROOT / a.run, OrderedDict(), args, logging.getLogger('s'))
res = m.psi_residual
C = bundle['dataset'].counts; st = bundle['dataset'].b_n; s = st.numpy()
P = (C / C.sum(-1, keepdim=True)).numpy(); N = 500
train = np.flatnonzero(~test); s_tr = s[train]

with torch.no_grad():
    H = torch.cat([m._enc_hidden(C[i], st[i]) for i in np.array_split(train, 20)])
    em, el = res.posterior(H)
em, el = em.numpy().astype(np.float64), el.numpy().astype(np.float64)
Sigma = torch.linalg.inv(res.precision()).detach().numpy().astype(np.float64)

# ── per-node shape of the encodings vs node sparsity ─────────────────────────
X = C[train].numpy().astype(np.float64)
L = X @ bundle['left_mask'].numpy().T; Np = X @ bundle['parent_mask'].numpy().T; R = Np - L
unobs = (Np == 0).mean(0); onesided = ((Np > 0) & ((L == 0) | (R == 0))).mean(0)
rng = np.random.default_rng(0)
samp = em + np.exp(el / 2) * rng.standard_normal(em.shape)
node = []
n = len(em)
for j in range(em.shape[1]):
    x = em[:, j]; sk = stats.skew(x); ku = stats.kurtosis(x)
    bc = (sk ** 2 + 1) / (ku + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    ks = stats.kstest(samp[:, j], 'norm', args=(0, np.sqrt(Sigma[j, j]))).statistic
    node.append(dict(node=j, unobserved=unobs[j], one_sided=onesided[j], skew=sk, excess_kurtosis=ku,
                     bimodality=bc, ks_vs_prior=ks, enc_sd=x.std(), prior_sd=np.sqrt(Sigma[j, j])))
pd.DataFrame(node).to_csv(a.out + '_nodes.csv', index=False)

# ── generation arms ──────────────────────────────────────────────────────────
mu_pool = em.mean(0); C_pool = np.cov(samp, rowvar=False)
L_pool = np.linalg.cholesky(C_pool + 1e-6 * np.eye(len(C_pool)))


@torch.no_grad()
def gen(b, mode):
    torch.manual_seed(5000 + b); g = np.random.default_rng(7000 + b); sb = torch.full((N,), b, dtype=torch.long)
    z = m._apply_uz(m.sample_u_prior(N, 'cpu'), sb, sample=True)
    if mode == 'prior':
        eps = res.sample_prior(N, 'cpu').numpy()
    elif mode == 'pooled_gauss':
        eps = mu_pool + g.standard_normal((N, len(mu_pool))) @ L_pool.T
    elif mode == 'pooled_emp':
        i = g.integers(0, len(em), N); eps = em[i] + np.exp(el[i] / 2) * g.standard_normal((N, em.shape[1]))
    else:
        rows = np.flatnonzero(s_tr == b)
        if mode == 'study_gauss':
            sb_samp = samp[rows]; Cb = np.cov(sb_samp, rowvar=False) + 1e-6 * np.eye(em.shape[1])
            eps = sb_samp.mean(0) + g.standard_normal((N, em.shape[1])) @ np.linalg.cholesky(Cb).T
        else:
            i = g.choice(rows, N); eps = em[i] + np.exp(el[i] / 2) * g.standard_normal((N, em.shape[1]))
    eps = torch.as_tensor(eps, dtype=torch.float32)
    p = m._tail(m._gated_props(z, sb, True, eps=eps))
    c = sample_counts(p, depth=100000)
    return (c / c.sum(-1, keepdim=True)).numpy()


out = []
for b in batches:
    real = P[(s == b) & test]
    for mode in ('prior', 'pooled_gauss', 'pooled_emp', 'study_gauss', 'study_emp'):
        gg = gen(int(b), mode)
        t = cd.debiased_terms(cd.to_space(real, 'clr'), cd.to_space(gg, 'clr'))
        out.append(dict(run=a.run, batch=int(b), mode=mode, d2=t['d2_off'], n2=t['n2_off'],
                        bc=energy_distance(real, gg, bray_curtis, 500, np.random.default_rng(b)),
                        real_rich=float((real > 0).sum(1).mean()), gen_rich=float((gg > 0).sum(1).mean())))
pd.DataFrame(out).to_csv(a.out + '_gen.csv', index=False)
print('done', a.out)

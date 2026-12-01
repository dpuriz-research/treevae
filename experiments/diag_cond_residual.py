#!/usr/bin/env python
"""Can a z-conditional prior for LTN's output residual close the gap?

LTN writes the tree log-odds as phi = mu(z) + eta. At generation eta ~ N(0, Sigma)
for every study, while the encoder places each study's eta at its own offset.
Here, after training and on TRAINING rows only, we regress the encoded eta (its
posterior mean) on z (u's posterior mean through the study map) and take the
residual covariance as the noise. Generation: u ~ prior, z = u + g(u, s),
eta ~ N(f(z), Sigma_r). The study still enters only through z.

Arms (u from the prior throughout): prior (as fitted) | linear f | MLP f |
study encodings (eta from each study's own training encodings; best case).
Scored on held-out rows: debiased CLR off-diagonal covariance error and
Bray-Curtis energy.

    python experiments/diag_cond_residual.py --run <ltn run> --out <csv>
"""
import argparse, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as cov
import cov_debiased as cd
from evaluate_paper_metrics import bray_curtis, energy_distance
from treevae.tree import sample_counts

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args(); torch.set_num_threads(2); rng = np.random.default_rng(0)
args = argparse.Namespace(tail_temp=1., tail_cutoff=.001, min_batch_n=15, require_holdout=True)
m, bundle, batches, _, cfg, test = cov.load_run(ROOT / a.run, OrderedDict(), args, logging.getLogger('c'))
res = m.psi_residual; C = bundle['dataset'].counts; st = bundle['dataset'].b_n; s = st.numpy()
P = (C / C.sum(-1, keepdim=True)).numpy(); N = 500
train = np.flatnonzero(~test)

with torch.no_grad():
    H = torch.cat([m._enc_hidden(C[i], st[i]) for i in np.array_split(train, 20)])
    mu, lv, _ = m._posterior(H)
    Z = m._apply_uz(mu, st[train], h=H, posterior=True, sample=False).numpy()
    em, el = res.posterior(H); em, el = em.numpy(), el.numpy()

fits = {'linear': Ridge(alpha=1.0).fit(Z, em),
        'mlp': MLPRegressor(hidden_layer_sizes=(256,), max_iter=300, early_stopping=True, random_state=0).fit(Z, em)}
noise = {}
for k, f in fits.items():
    r = em - f.predict(Z)
    S = np.cov(r, rowvar=False) + np.diag(np.exp(el).mean(0))
    noise[k] = np.linalg.cholesky(S + 1e-6 * np.eye(len(S)))
r2 = {k: 1 - ((em - f.predict(Z)) ** 2).sum() / ((em - em.mean(0)) ** 2).sum() for k, f in fits.items()}


@torch.no_grad()
def gen(b, mode):
    torch.manual_seed(5000 + b); g = np.random.default_rng(7000 + b); sb = torch.full((N,), b, dtype=torch.long)
    z = m._apply_uz(m.sample_u_prior(N, 'cpu'), sb, sample=True)
    if mode == 'prior':
        eps = res.sample_prior(N, 'cpu')
    elif mode == 'study_encodings':
        rows = np.flatnonzero(s[train] == b); i = g.choice(rows, N)
        eps = torch.as_tensor(em[i] + np.exp(el[i] / 2) * g.standard_normal((N, em.shape[1])), dtype=torch.float32)
    else:
        mean = fits[mode].predict(z.numpy())
        eps = torch.as_tensor(mean + g.standard_normal((N, mean.shape[1])) @ noise[mode].T, dtype=torch.float32)
    p = m._tail(m._gated_props(z, sb, True, eps=eps))
    c = sample_counts(p, depth=100000)
    return (c / c.sum(-1, keepdim=True)).numpy()


out = []
for b in batches:
    real = P[(s == b) & test]
    for mode in ('prior', 'linear', 'mlp', 'study_encodings'):
        gg = gen(int(b), mode)
        t = cd.debiased_terms(cd.to_space(real, 'clr'), cd.to_space(gg, 'clr'))
        out.append(dict(run=a.run, batch=int(b), mode=mode, d2=t['d2_off'], n2=t['n2_off'],
                        bc=energy_distance(real, gg, bray_curtis, 500, np.random.default_rng(b)),
                        r2_linear=r2['linear'], r2_mlp=r2['mlp']))
pd.DataFrame(out).to_csv(a.out, index=False); print('done', a.out, r2)

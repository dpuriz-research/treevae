#!/usr/bin/env python
"""Is the prior/posterior gap in the latent u? Generation with u from the prior,
from each study's own training encodings, from encodings pooled over ALL
studies, or from a 50-component Gaussian mixture fitted to the pooled
encodings (a shared prior on u fitted after training) (study map, decoder and any
output residual unchanged; a residual, if present, is always drawn from its
prior). Scored on each study's held-out rows: debiased CLR off-diagonal
covariance error (0 = real, 1 = zero covariance) and Bray-Curtis energy.

    python experiments/diag_u_source.py --run <run_dir> --out <csv>
"""
import argparse, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as cov
import cov_debiased as cd
from evaluate_paper_metrics import bray_curtis, energy_distance
from treevae.tree import sample_counts

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args(); torch.set_num_threads(1)
args = argparse.Namespace(tail_temp=1., tail_cutoff=.001, min_batch_n=15, require_holdout=True)
m, bundle, batches, kind, cfg, test = cov.load_run(ROOT / a.run, OrderedDict(), args, logging.getLogger('u'))
C = bundle['dataset'].counts; st = bundle['dataset'].b_n; s = st.numpy()
P = (C / C.sum(-1, keepdim=True)).numpy(); N = 500
depth = int(cfg.get('count_depth', 100000)) if str(cfg.get('count_depth', '')).isdigit() else 100000


train_all = np.flatnonzero(~test)
with torch.no_grad():
    MU, LV, _ = m._posterior(torch.cat([m._enc_hidden(C[i], st[i]) for i in np.array_split(train_all, 20)]))
U_pool = (MU + torch.exp(LV / 2) * torch.randn_like(MU)).numpy()
gmm = GaussianMixture(50, covariance_type='full', reg_covar=1e-4, random_state=0).fit(U_pool)


@torch.no_grad()
def gen(b, mode, mu, lv):
    torch.manual_seed(5000 + b); sb = torch.full((N,), b, dtype=torch.long)
    if mode == 'prior':
        u = m.sample_u_prior(N, 'cpu')
    elif mode == 'q_u_pooled':
        i = torch.as_tensor(np.random.default_rng(6000 + b).integers(0, len(MU), N))
        u = MU[i] + torch.exp(LV[i] / 2) * torch.randn(N, MU.shape[1])
    elif mode == 'gmm_pooled':
        gmm.random_state = 6000 + b
        u = torch.as_tensor(gmm.sample(N)[0], dtype=torch.float32)[torch.randperm(N)]
    else:
        i = torch.as_tensor(np.random.default_rng(6000 + b).integers(0, len(mu), N))
        u = mu[i] + torch.exp(lv[i] / 2) * torch.randn(N, mu.shape[1])
    z = m._apply_uz(u, sb, sample=True)
    p = m._tail(m._gated_props(z, sb, True))
    c = sample_counts(p, depth=depth)
    return (c / c.sum(-1, keepdim=True)).numpy()


rows = []
with torch.no_grad():
    for b in batches:
        tr = np.flatnonzero((s == b) & ~test); real = P[(s == b) & test]
        mu, lv, _ = m._posterior(m._enc_hidden(C[tr], st[tr]))
        for mode in ('prior', 'q_u_study', 'q_u_pooled', 'gmm_pooled'):
            g = gen(int(b), mode, mu, lv)
            t = cd.debiased_terms(cd.to_space(real, 'clr'), cd.to_space(g, 'clr'))
            rows.append(dict(run=a.run, model=kind, batch=int(b), mode=mode, d2=t['d2_off'], n2=t['n2_off'],
                             bc=energy_distance(real, g, bray_curtis, 500, np.random.default_rng(b))))
pd.DataFrame(rows).to_csv(a.out, index=False); print('done', a.out)

#!/usr/bin/env python
"""Reference rows for diag_ltn_eta_study.py: any model's prior generation,
scored exactly as that script scores its arms (500 draws per study at the
model's own depth against the study's held-out rows): debiased CLR off-diagonal covariance
terms, Bray-Curtis energy, richness, sibling-taxa CLR correlation and
presence/absence alignment.

  --modes prior        u from the prior (default)
  --modes study_u      u drawn from q(u | x) of the target study's own training
                       rows (generate's vamp mode): the best any prior on u could
                       do with this decoder, comparable to the LTN study_joint arm
  --modes study_u_gauss  a Gaussian (Ledoit-Wolf) fitted after training to the
                       study's q-draws of u, sampled (a two-stage per-study prior)

    python experiments/diag_ref_gen.py --run <run> --out <prefix> [--modes prior,study_u]
"""
import argparse, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as cov
import cov_debiased as cd
from evaluate_paper_metrics import bray_curtis, energy_distance
from treevae.eval_metrics import clr
from treevae.tree import sample_counts

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--modes', default='prior')
a = ap.parse_args(); torch.set_num_threads(4)
args = argparse.Namespace(tail_temp=1., tail_cutoff=.001, min_batch_n=15, require_holdout=True)
m, bundle, batches, kind, cfg, test = cov.load_run(ROOT / a.run, OrderedDict(), args, logging.getLogger('r'))
C = bundle['dataset'].counts; s = bundle['dataset'].b_n.numpy()
P = (C / C.sum(-1, keepdim=True)).numpy(); K = P.shape[1]; N = 500

PM = bundle['parent_mask'].numpy() > 0
lca = np.full((K, K), K, dtype=int)
for leaves in sorted((np.flatnonzero(r) for r in PM), key=len, reverse=True):
    lca[np.ix_(leaves, leaves)] = len(leaves)
iu = np.triu_indices(K, 1); sib = lca[iu] == 2


def sib_corr(X):
    c = np.nan_to_num(np.corrcoef(clr(X, eps=1e-6), rowvar=False))
    return float(c[iu][sib].mean())


def pa_align(R, G):
    a_, b_ = np.cov((R > 0).astype(float), rowvar=False)[iu], np.cov((G > 0).astype(float), rowvar=False)[iu]
    return float(a_ @ b_ / max(np.linalg.norm(a_) * np.linalg.norm(b_), 1e-15))


out = []
with torch.no_grad():
    for b in batches:
      real = P[(s == b) & test]; tr_b = np.flatnonzero((s == b) & ~test)
      for mode in a.modes.split(','):
        torch.manual_seed(5000 + int(b))
        if mode == 'prior':
            props = m.generate(batch_id=int(b), n=N, mode='prior')
        elif mode == 'study_u':
            props = m.generate(batch_id=int(b), n=N, mode='vamp', vamp_counts=C[tr_b],
                               vamp_s=bundle['dataset'].b_n[tr_b])
        else:                                                   # study_u_gauss
            from sklearn.covariance import LedoitWolf
            mu_, lv_ = m.encode(C[tr_b], bundle['dataset'].b_n[tr_b])
            Ub = (mu_ + (lv_ / 2).exp() * torch.randn_like(mu_)).double().numpy()
            lw = LedoitWolf().fit(Ub); g = np.random.default_rng(7000 + int(b))
            u = lw.location_ + g.standard_normal((N, Ub.shape[1])) @ np.linalg.cholesky(lw.covariance_ + 1e-9 * np.eye(Ub.shape[1])).T
            sb = torch.full((N,), int(b), dtype=torch.long)
            z = m._apply_uz(torch.as_tensor(u, dtype=torch.float32), sb, sample=True)
            props = m._tail(m._gated_props(z, sb, True))
        props = props[0] if isinstance(props, tuple) else props
        c = sample_counts(props, depth=m._resolve_depth(n=N, batch_id=int(b)))   # fixed, or the study's real depths
        gg = (c / c.sum(-1, keepdim=True).clamp_min(1)).numpy()
        t = cd.debiased_terms(cd.to_space(real, 'clr'), cd.to_space(gg, 'clr'))
        out.append(dict(run=a.run, model=kind, batch=int(b), mode=mode, d2=t['d2_off'], n2=t['n2_off'],
                        bc=energy_distance(real, gg, bray_curtis, 500, np.random.default_rng(int(b))),
                        real_rich=float((real > 0).sum(1).mean()), gen_rich=float((gg > 0).sum(1).mean()),
                        real_sib=sib_corr(real), gen_sib=sib_corr(gg), pa_align=pa_align(real, gg)))
pd.DataFrame(out).to_csv(a.out + '_gen.csv', index=False)
print('done', a.out)

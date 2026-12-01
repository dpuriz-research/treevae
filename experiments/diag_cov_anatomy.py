#!/usr/bin/env python
"""What does each model get wrong in the between-taxon covariance?

Healthy cohort, study-conditioned neural fits; prior draws (500 per study)
against each study's real rows. Per study, then averaged over studies:
  scale      ||off(G)|| / ||off(R)||   (generated vs real off-diagonal size)
  alignment  <off(R), off(G)> / (||off R|| ||off G||)   (direction, 1 = same)
for (a) CLR covariance on all taxa, (b) presence/absence covariance, and
(c) CLR covariance on the subcomposition of taxa present in >= 90% of the
study's real rows. Plus, for pairs of taxa grouped by relatedness (number of
taxa under their lowest common ancestor in the tree), the mean CLR correlation
in real vs generated data.

    python experiments/diag_cov_anatomy.py --run <run> --out <csv prefix>
"""
import argparse, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as cov
from treevae.eval_metrics import clr

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); torch.set_num_threads(2)
args = argparse.Namespace(tail_temp=1., tail_cutoff=.001, min_batch_n=15, require_holdout=True)
m, bundle, batches, kind, cfg, test = cov.load_run(ROOT / a.run, OrderedDict(), args, logging.getLogger('a'))
C = bundle['dataset'].counts; s = bundle['dataset'].b_n.numpy()
P = (C / C.sum(-1, keepdim=True)).numpy(); K = P.shape[1]

# relatedness: size of the smallest clade (internal node leaf set) holding both taxa
PM = bundle['parent_mask'].numpy() > 0                      # (n_nodes, K): leaves under each node
lca = np.full((K, K), K, dtype=int)
for leaves in sorted((np.flatnonzero(r) for r in PM), key=len, reverse=True):
    lca[np.ix_(leaves, leaves)] = len(leaves)                # smaller clades overwrite larger
BUCKETS = [(2, 2, 'siblings'), (3, 8, '3-8'), (9, 30, '9-30'), (31, 80, '31-80'), (81, K, '81+')]
iu = np.triu_indices(K, 1)


def off_stats(R, G):
    SR, SG = np.cov(R, rowvar=False), np.cov(G, rowvar=False)
    ju = np.triu_indices(SR.shape[0], 1)
    a_, b_ = SR[ju], SG[ju]
    nr, ng = np.linalg.norm(a_), np.linalg.norm(b_)
    return ng / max(nr, 1e-15), float(a_ @ b_ / max(nr * ng, 1e-15))


def corr(X):
    c = np.corrcoef(X, rowvar=False)
    return np.nan_to_num(c)


rows, rel = [], []
with torch.no_grad():
    for b in batches:
        R = P[s == b]
        torch.manual_seed(9000 + int(b))
        _, g = m.generate(batch_id=int(b), n=500, mode='prior', return_counts=True)
        G = (g / g.sum(-1, keepdim=True)).numpy()
        rec = dict(run=a.run, model=kind, batch=int(b), n_real=len(R))
        rec['clr_scale'], rec['clr_align'] = off_stats(clr(R, eps=1e-6), clr(G, eps=1e-6))
        rec['pa_scale'], rec['pa_align'] = off_stats((R > 0).astype(float), (G > 0).astype(float))
        common = (R > 0).mean(0) >= 0.9
        if common.sum() >= 5:
            sub = lambda M: M[:, common] / np.clip(M[:, common].sum(1, keepdims=True), 1e-12, None)
            rec['common_scale'], rec['common_align'] = off_stats(clr(sub(R), eps=1e-6), clr(sub(G), eps=1e-6))
            rec['n_common'] = int(common.sum())
        rows.append(rec)
        cr, cg = corr(clr(R, eps=1e-6)), corr(clr(G, eps=1e-6))
        for lo, hi, lab in BUCKETS:
            mask = (lca[iu] >= lo) & (lca[iu] <= hi)
            if mask.any():
                rel.append(dict(run=a.run, model=kind, batch=int(b), bucket=lab, n_pairs=int(mask.sum()),
                                real_corr=float(cr[iu][mask].mean()), gen_corr=float(cg[iu][mask].mean())))
pd.DataFrame(rows).to_csv(a.out + '_anatomy.csv', index=False)
pd.DataFrame(rel).to_csv(a.out + '_relatedness.csv', index=False)
print('done', a.out)

#!/usr/bin/env python
"""How does each model reconstruct absences? Healthy cohort, held-out rows.

Each held-out sample (up to 200 per study) is encoded and decoded 10 times
(counts at the sample's own depth). Reported per study:
  false_presence         share of the sample's absent taxa that its
                         reconstruction detects, overall and split by the
                         taxon's prevalence in the study's training rows
                         (rare < 20%, common >= 50%)
  false_absence          share of present taxa the reconstruction misses
  real_rich / rec_rich   taxa detected per sample, real vs reconstructed
  fp_median_abund        median relative abundance of a falsely present taxon

    python experiments/diag_zero_recon.py --run <run> --out <csv>
"""
import argparse, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as cov

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); torch.set_num_threads(2); torch.manual_seed(0)
args = argparse.Namespace(tail_temp=1., tail_cutoff=.001, min_batch_n=15, require_holdout=True)
m, bundle, batches, kind, cfg, test = cov.load_run(ROOT / a.run, OrderedDict(), args, logging.getLogger('z'))
C = bundle['dataset'].counts; st = bundle['dataset'].b_n; s = st.numpy()
rows = []
with torch.no_grad():
    for b in batches:
        idx = np.flatnonzero((s == b) & test)[:200]
        prev = (C[np.flatnonzero((s == b) & ~test)] > 0).float().mean(0).numpy()
        x = C[idx]
        rep = m.reconstruct_predictive(x, st[idx], n_rep=10).reshape(10, len(idx), -1)   # counts
        pres = (rep > 0).numpy(); M = pres.shape[0]
        real = (x > 0).numpy()[None]; absent = ~real
        rp = (rep / rep.sum(-1, keepdim=True).clamp_min(1)).numpy()
        fp, fn = pres & absent, ~pres & real
        rare, common = prev < 0.2, prev >= 0.5
        rows.append(dict(run=a.run, model=kind, batch=int(b), n=len(idx),
                         false_presence=fp.sum() / max(absent.sum() * M, 1),
                         false_presence_rare=(fp & rare).sum() / max((absent & rare).sum() * M, 1),
                         false_presence_common=(fp & common).sum() / max((absent & common).sum() * M, 1),
                         false_absence=fn.sum() / max(real.sum() * M, 1),
                         real_rich=float(real.sum(-1).mean()), rec_rich=float(pres.sum(-1).mean()),
                         fp_median_abund=float(np.median(rp[fp])) if fp.any() else np.nan))
pd.DataFrame(rows).to_csv(a.out, index=False); print('done', a.out)

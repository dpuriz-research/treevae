#!/usr/bin/env python
"""Score prior generation after summing taxa to a coarser rank (genus, family, phylum).

For one held-out run: 500 prior draws per study, and the study's real held-out
rows, both summed from species to each rank with curatedMetagenomicData's
taxonomy, then per study (equal weight over studies):
  bc        Bray-Curtis energy statistic (evaluate_paper_metrics), 0 = matches
  cov_off   debiased CLR off-diagonal covariance error (cov_debiased), 0 = real
  extra     groups detected per sample, generated minus real
  spread    mean pairwise Bray-Curtis within the study, generated / real
  avg_bc    Bray-Curtis between the study's average generated and real composition
A 'train rows' reference (the study's own training rows in place of generated
draws) is written alongside, per run, as the floor for each statistic.

    python experiments/eval_coarse_rank.py --run <run_dir> --out <csv>
"""
import argparse, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as ecf
import cov_debiased as cd
from evaluate_paper_metrics import bray_curtis, energy_distance

RANKS = ['species', 'genus', 'family', 'phylum']


def spread(X, rng, k=200):
    if len(X) > k:
        X = X[rng.choice(len(X), k, replace=False)]
    d = 0.5 * np.abs(X[:, None, :] - X[None, :, :]).sum(-1)
    return d[np.triu_indices(len(X), 1)].mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n-gen', type=int, default=500)
    a = ap.parse_args(); torch.set_num_threads(1)
    args = argparse.Namespace(tail_temp=1.0, tail_cutoff=1e-3, min_batch_n=15, require_holdout=True)
    m, bundle, batches, _, cfg, test = ecf.load_run(ROOT / a.run, OrderedDict(), args, logging.getLogger('x'))
    tax = pd.read_parquet(ROOT / 'curatedMetagenomicData_output/taxonomy.parquet').set_index('taxon_id')
    taxa = list(bundle['taxa'])
    groups = {}
    for r in RANKS:
        lab = [tax.loc[t, r] if r != 'species' else t for t in taxa]
        lab = ['NA' if (x is None or x != x) else x for x in lab]
        names = sorted(set(lab))
        G = np.zeros((len(taxa), len(names)))
        G[np.arange(len(taxa)), [names.index(x) for x in lab]] = 1
        groups[r] = G
    C = bundle['dataset'].counts; st = bundle['dataset'].b_n.numpy()
    P = (C / C.sum(-1, keepdim=True)).numpy()
    rows = []
    for b in batches:
        real = P[(st == b) & test]; train = P[(st == b) & ~test]
        torch.manual_seed(9200 + int(b))
        with torch.no_grad():
            _, g = m.generate(batch_id=int(b), n=a.n_gen, mode='prior', return_counts=True)
        gen = g.numpy(); gen = gen / gen.sum(1, keepdims=True)
        for source, Y in (('model', gen), ('train rows', train)):
            for r in RANKS:
                R, Yr = real @ groups[r], Y @ groups[r]
                rng = np.random.default_rng(int(b))
                t = cd.debiased_terms(cd.to_space(R, 'clr'), cd.to_space(Yr, 'clr'))
                rows.append(dict(run=a.run, model=cfg.get('_model_tag', cfg['model']), seed=cfg.get('train_seed'),
                                 source=source, rank=r, n_groups=R.shape[1], batch=int(b),
                                 bc=energy_distance(R, Yr, bray_curtis, 500, rng),
                                 d2=t['d2_off'], n2=t['n2_off'],
                                 extra=float((Yr > 0).sum(1).mean() - (R > 0).sum(1).mean()),
                                 spread_real=spread(R, rng), spread_gen=spread(Yr, rng),
                                 avg_bc=float(0.5 * np.abs(R.mean(0) - Yr.mean(0)).sum())))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print('done', a.out)


if __name__ == '__main__':
    main()

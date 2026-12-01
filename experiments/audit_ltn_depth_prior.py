#!/usr/bin/env python
"""Score existing 100k and scaled-depth LTN checkpoints with identical prior-only code.

Uses the completed phylogenetic arm of randtree as the recovered 100k reference.
No fitting or checkpoint modification. Each task handles one cohort, all seeds.
"""
from __future__ import annotations
import csv
import json
import logging
import os
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import evaluate_cov_frobenius as ecf
import evaluate_mmd as mmd
from evaluate_paper_metrics import bray_curtis, energy_distance, RNG_SEED

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs/_audit/generation_20261107'
COHORTS = ['combined4', 'combined10', 'disease_nonnewborn', 'healthy_nonnewborn']


def manifest(name):
    with (ROOT / f'experiments/{name}_runs.tsv').open() as fh:
        return list(csv.DictReader((l for l in fh if not l.startswith('#')), delimiter='\t'))


def normalized(cfg):
    ignore = {'out_dir', 'count_depth', 'depth_gen', 'min_rarefied_depth', 'rarefy_frac',
              'rarefy_soft_floor', 'rarefy_soft_power', 'gen_direct_compositions',
              'poisson_depth', 'shuffle_tree_tips', 'tree_seed'}
    assert not cfg.get('gen_direct_compositions', False)
    assert not cfg.get('poisson_depth', False)
    assert not cfg.get('shuffle_tree_tips', False)
    return {k:v for k,v in cfg.items() if not k.startswith('_') and k not in ignore}


def main():
    os.chdir(ROOT)
    # The full generation pipeline was not repeatable under reseeding with
    # four threads; the same check reproduced exactly with a single thread.
    # This check does not isolate the responsible numerical/sampling kernel.
    torch.set_num_threads(1)
    cohort = COHORTS[int(os.environ.get('SLURM_ARRAY_TASK_ID', '0'))]
    phy = [r for r in manifest('randtree') if r['arm'] == f'{cohort}/phylo']
    depths = manifest('depth_rerun')
    rows = []
    args = SimpleNamespace(tail_temp=1., tail_cutoff=.001, min_batch_n=15, require_holdout=True)
    cache = OrderedDict()
    logging.basicConfig(level=logging.INFO)
    for reference in phy:
        cfg = json.loads((ROOT / reference['config']).read_text())
        stem = Path(cfg['_randtree']['source_config']).stem
        scaled = next(r for r in depths if int(r['seed']) == int(reference['seed'])
                      and '/nreads1k/' in r['run_dir'] and r['run_dir'].endswith('/'+stem))
        alt = json.loads((ROOT / scaled['config']).read_text())
        assert normalized(cfg) == normalized(alt)
        x = json.loads((ROOT/reference['run_dir']/'holdout_split.json').read_text())
        y = json.loads((ROOT/scaled['run_dir']/'holdout_split.json').read_text())
        assert x['test_ids_sha1'] == y['test_ids_sha1']
        reference_gammas = None
        for arm, r in [('fixed100k', reference), ('scaled', scaled)]:
            loaded = ecf.load_run(ROOT/r['run_dir'], cache, args, logging.getLogger('depth-audit'))
            assert loaded is not None
            model, bundle, batches, _, config, mask = loaded
            if reference_gammas is None:
                reference_gammas = mmd.bandwidths(bundle, batches, mask)
            # Compare both arms in the SAME RKHS. The reference is chosen in
            # advance (100k real test data), not tuned to either model's score.
            gammas = reference_gammas
            terms = []
            for batch, real, gen in ecf.prior_draws(model, bundle, batches, 200, mask):
                rng = np.random.default_rng(RNG_SEED + batch)
                cov = ecf.cov_terms(real, gen, floor=True)
                kernels = mmd.batch_terms(real, gen, gammas, 500, rng)
                terms.append(dict(gen_bray_curtis=energy_distance(real, gen, bray_curtis, 500, rng),
                    gen_richness_sq=float(((real>0).sum(1).mean()-(gen>0).sum(1).mean())**2),
                    real_richness=float((real>0).sum(1).mean()), gen_richness=float((gen>0).sum(1).mean()),
                    gen_cov_offdiag=cov['offdiag'], gen_mmd2_clr=kernels['mmd2_clr'],
                    gen_mmd2_prop=kernels['mmd2_prop']))
            values = {k:float(np.mean([t[k] for t in terms])) for k in terms[0]}
            values['gen_richness_rmse'] = float(np.sqrt(values['gen_richness_sq']))
            rows.append(dict(cohort=cohort, arm=arm, seed=int(r['seed']), test_ids_sha1=x['test_ids_sha1'],
                             n_eval_rows=int(mask.sum()), n_batches_scored=len(batches),
                             gamma_clr=gammas['clr'], gamma_prop=gammas['prop'],
                             eval_threads=torch.get_num_threads(), **values))
            print(cohort,arm,r['seed'],values,flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/f'ltn_100k_scaled_{cohort}.csv', index=False)


if __name__ == '__main__':
    main()

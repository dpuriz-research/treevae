#!/usr/bin/env python
"""Score prior draws only using the thesis's existing metric implementations."""
import argparse
import json
import logging
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import evaluate_cov_frobenius as ecf
import evaluate_mmd as mmd
from evaluate_paper_metrics import energy_distance, bray_curtis, RNG_SEED


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', type=Path, required=True)
    args = ap.parse_args()
    args.tail_temp, args.tail_cutoff = 1.0, 0.001
    args.min_batch_n, args.require_holdout = 15, True
    logging.basicConfig(level=logging.INFO)
    loaded = ecf.load_run(args.run_dir, OrderedDict(), args, logging.getLogger('randtree'))
    if loaded is None:
        raise RuntimeError('No eligible held-out batches')
    model, bundle, batches, model_type, cfg, rows = loaded
    assert cfg['model'] == 'tree' and not model.direct_compositions
    gammas = mmd.bandwidths(bundle, batches, rows)
    records = []
    for batch, real, gen in ecf.prior_draws(model, bundle, batches, 200, rows):
        rng = np.random.default_rng(RNG_SEED + batch)
        cov = ecf.cov_terms(real, gen, floor=True)
        terms = mmd.batch_terms(real, gen, gammas, 500, rng)
        records.append(dict(batch=batch,
            gen_bray_curtis=energy_distance(real, gen, bray_curtis, 500, rng),
            gen_richness_sq=float(((real > 0).sum(1).mean() - (gen > 0).sum(1).mean()) ** 2),
            real_richness=float((real > 0).sum(1).mean()),
            gen_richness=float((gen > 0).sum(1).mean()),
            gen_cov_offdiag=cov['offdiag'], gen_cov_offdiag_floor=cov['offdiag_floor'],
            gen_mmd2_clr=terms['mmd2_clr'], gen_mmd2_prop=terms['mmd2_prop']))
    df = pd.DataFrame(records)
    result = dict(eval_split='test', generation_mode='prior', cohort=cfg['_randtree'].get('cohort', args.run_dir.parent.name),
                  arm=cfg['_randtree']['arm'], train_seed=cfg['train_seed'],
                  tree_seed=cfg['tree_seed'], holdout_seed=cfg['holdout']['seed'],
                  n_eval_rows=int(rows.sum()), K=int(bundle['K']), n_batches_scored=len(batches),
                  eval_seed=RNG_SEED, gen_floor=200, cap_per_batch=500,
                  tail_temp=1.0, tail_cutoff=0.001, gamma_clr=gammas['clr'], gamma_prop=gammas['prop'],
                  **{k: float(df[k].mean()) for k in df if k != 'batch'})
    result['gen_richness_rmse'] = float(np.sqrt(result['gen_richness_sq']))
    df.to_csv(args.run_dir / 'metrics_prior_per_batch.csv', index=False)
    path = args.run_dir / 'metrics_prior_test.json'
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(path)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

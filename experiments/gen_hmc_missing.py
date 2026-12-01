#!/usr/bin/env python
"""Held-out replicates for the three HMC thesis cells that were never run.

Full observation-dependent covariance (LN, LTN) and PLN with the Dirichlet
VampPrior on hmc_qc. The two full Sigma(z) cells set hetero_f64 (float64
Cholesky for their KL; the float32 LU inverse fails on HMC within ~8 epochs). Same transformation as gen_holdout_configs.py: the
in-sample config plus a 70/30 within-study split (seed s), train_seed s, and
the held-out output path. Seeds 0-4.
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
SRC = [('sec331_100k_hetero', 'configs/treevae/sec331_100k_hetero/hmc/hmc_qc_ln_full_het.json', 'hetero'),
       ('sec331_100k_hetero', 'configs/treevae/sec331_100k_hetero/hmc/hmc_qc_ltn_full_het.json', 'hetero'),
       ('sec331_100k_dirichlet10', 'configs/treevae/sec331_100k_dirichlet10/hmc/hmc_qc_pln_uvampdir10.json', 'prior')]
rows = []
for root, src, tag in SRC:
    base = json.loads((ROOT / src).read_text()); name = Path(src).stem
    for seed in range(5):
        cfg = dict(base, holdout={'test_frac': 0.3, 'seed': seed}, train_seed=seed,
                   out_dir=f'outputs/holdout/s{seed}/{root}/hmc_qc/{name}')
        cfg['_holdout_source'] = {'config': src, 'run_dir': base['out_dir'], 'tags': [tag]}
        if tag == 'hetero':
            cfg['hetero_f64'] = True
        dst = ROOT / f'configs/treevae/holdout/hmc/s{seed}__{root}__{name}.json'
        assert not dst.exists(), dst
        dst.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(dst.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, cell=name, table=tag))
with (ROOT / 'experiments/hmc_missing_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')

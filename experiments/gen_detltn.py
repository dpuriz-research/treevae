#!/usr/bin/env python
"""Deterministic-decoder LTN on the full healthy cohort (study-conditioned, neural).

Same as the factorial's study-conditioned neural LTN except the output residual
is removed (psi_cov="none", as in gen_cmd_detdec.py): the tree log-odds are
mu(z) exactly, so the only randomness after the latent is count sampling and
there is no residual for study information to hide in. Latent 16 (as the
factorial) and 64 (all variation must now pass through z). Cap 3000 epochs,
seeds 0-4, comparable to the converged stochastic LTN (pseudocount arm c=0).
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for seed in range(5):
    base = json.loads((ROOT / f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_ltn_studyon_neural.json').read_text())
    for L in (16, 64):
        cfg = dict(base, psi_cov='none', latent_dim=L, epochs=3000,
                   out_dir=f'outputs/detltn/s{seed}/healthy_ltn_det_L{L}')
        cfg.pop('glasso_lambda', None); cfg.pop('_healthy_factorial', None)
        cfg['_detltn'] = dict(base='full_healthy_factorial ltn study-on neural', latent_dim=L, residual='none')
        p = ROOT / f'configs/treevae/detltn/s{seed}__healthy_ltn_det_L{L}.json'
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(p.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, latent=L))
with (ROOT / 'experiments/detltn_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')

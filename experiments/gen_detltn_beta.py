#!/usr/bin/env python
"""LTN with no output residual (latent 64) at higher KL weight beta = 4, 8.

With no residual, the prior/posterior mismatch sits entirely in u (u carries
study structure the study map does not recreate). A larger beta pulls each
q(u | x, s) toward the shared prior, which may push that structure into z.
Otherwise identical to gen_detltn.py's L64 arm; seeds 0-4, cap 3000.
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for seed in range(5):
    base = json.loads((ROOT / f'configs/treevae/detltn/s{seed}__healthy_ltn_det_L64.json').read_text())
    for b in (4, 8):
        cfg = dict(base, beta=float(b), out_dir=f'outputs/detltn/s{seed}/healthy_ltn_det_L64_beta{b}')
        cfg['_detltn'] = dict(base['_detltn'], beta=b)
        p = ROOT / f'configs/treevae/detltn/s{seed}__healthy_ltn_det_L64_beta{b}.json'
        p.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(p.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, beta=b))
with (ROOT / 'experiments/detltn_beta_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')

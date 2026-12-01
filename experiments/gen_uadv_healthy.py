#!/usr/bin/env python
"""Adversarial study penalty on u (u_adv_weight), healthy cohort, study-conditioned.

The u-source diagnostic showed the prior matches the POOLED encodings of u
but not each study's, i.e. u carries study structure the study map does not
recreate. This tests forcing u to be study-free with the existing gradient-
reversal classifier on u. Models: DM (factorial study-on neural) and LTN with
no output residual at latent 64 (gen_detltn.py). Weights 1 and 10, seeds 0-4.
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for seed in range(5):
    bases = {'dm': f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_dm_studyon_neural.json',
             'ltn_det_L64': f'configs/treevae/detltn/s{seed}__healthy_ltn_det_L64.json'}
    for name, src in bases.items():
        base = json.loads((ROOT / src).read_text())
        for w in (1, 10):
            cfg = dict(base, u_adv_weight=float(w), epochs=3000,
                       out_dir=f'outputs/uadv/s{seed}/healthy_{name}_uadv{w}')
            cfg['_uadv'] = dict(base=src, u_adv_weight=w)
            p = ROOT / f'configs/treevae/uadv/s{seed}__healthy_{name}_uadv{w}.json'
            p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(cfg, indent=2) + '\n')
            rows.append(dict(config=str(p.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, model=name, weight=w))
with (ROOT / 'experiments/uadv_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')

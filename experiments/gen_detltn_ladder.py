#!/usr/bin/env python
"""Deterministic-decoder LTN (no output residual, latent 64) at beta 10/100/1000.

With no residual, the tree log-odds are mu(z) exactly, so every sample's
information must pass through u, and the prior/posterior mismatch sits in u
(gen_detltn_beta.py: beta 4/8 barely moved it). A much larger KL weight pulls
each q(u | x, s) toward the shared prior; the study map z = u + xattn(u, s)
carries no KL, so study structure has to move there if the fit is to keep it.
Same ladder as gen_beta_ladder.py: 0 -> 1 over 20 epochs, then x10 per 100
epochs; early stopping counts from the target. Base: gen_detltn.py's L64 arm.
Seeds 0-4, cap 3000.

Configs:  configs/treevae/detltn/s<seed>__healthy_ltn_det_L64_beta<b>_ladder.json
Runs:     outputs/detltn/s<seed>/healthy_ltn_det_L64_beta<b>_ladder
Manifest: experiments/detltn_ladder_runs.tsv
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for seed in range(5):
    base = json.loads((ROOT / f'configs/treevae/detltn/s{seed}__healthy_ltn_det_L64.json').read_text())
    for b in (10, 100, 1000):
        cfg = dict(base, beta=float(b), beta_schedule='log_ladder', kl_warmup=20,
                   beta_ladder_epochs_per_decade=100,
                   out_dir=f'outputs/detltn/s{seed}/healthy_ltn_det_L64_beta{b}_ladder')
        cfg['_detltn'] = dict(base['_detltn'], beta=b, schedule='log_ladder: 0->1 over 20 epochs, then x10 per 100 epochs')
        p = ROOT / f'configs/treevae/detltn/s{seed}__healthy_ltn_det_L64_beta{b}_ladder.json'
        assert not p.exists(), p
        p.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(p.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, beta=b))
with (ROOT / 'experiments/detltn_ladder_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')

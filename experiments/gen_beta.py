#!/usr/bin/env python
"""LTN with a heavier KL weight (beta > 1): trade reconstruction for generation.

Base: the full-healthy factorial's study-conditioned neural LTN. beta in
{2, 4, 8} multiplies both KL terms (latent u and residual eps). Epoch cap 3000
with the usual patience 60; the beta = 1 reference at the same cap is the
pseudocount sweep's c = 0 arm (experiments/pseudocount_runs.tsv).
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for seed in range(5):
    base = json.loads((ROOT / f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_ltn_studyon_neural.json').read_text())
    for b in (2, 4, 8):
        cfg = dict(base, beta=float(b), epochs=3000, out_dir=f'outputs/beta/s{seed}/healthy_ltn_beta{b}')
        cfg.pop('_healthy_factorial', None)
        cfg['_beta'] = dict(beta=b, base=f'full_healthy_factorial s{seed} ltn study-on neural', epochs=3000)
        path = ROOT / f'configs/treevae/beta/s{seed}__healthy_ltn_beta{b}.json'
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(path.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, beta=b))
with (ROOT / 'experiments/beta_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')

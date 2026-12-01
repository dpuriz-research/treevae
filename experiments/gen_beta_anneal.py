#!/usr/bin/env python
"""LTN started at an extreme KL weight and annealed DOWN to beta = 1.

At beta = 1000 both latents are too costly and the study moves into the study
map (the only part without a KL); the question is whether it stays there once
beta returns to 1, giving beta-1000 study averages with beta-1 reconstruction.
Schedule anneal_down (train_treevae.py): beta_start for 300 epochs, then /10
every 100 epochs to 1; early stopping counts only after that. Base: the
full-healthy factorial's study-conditioned neural LTN (as gen_beta.py), seeds 0-4.
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for seed in range(5):
    base = json.loads((ROOT / f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_ltn_studyon_neural.json').read_text())
    for start in (1000, 100):
        cfg = dict(base, beta=1.0, epochs=3000, beta_schedule='anneal_down', beta_start=float(start), beta_hold_epochs=300,
                   beta_ladder_epochs_per_decade=100, out_dir=f'outputs/beta/s{seed}/healthy_ltn_anneal{start}')
        cfg.pop('_healthy_factorial', None)
        cfg['_beta'] = dict(schedule=f'anneal_down from {start}: 300 epochs, then /10 per 100 epochs to 1', base=f'full_healthy_factorial s{seed} ltn study-on neural')
        p = ROOT / f'configs/treevae/beta/s{seed}__healthy_ltn_anneal{start}.json'
        p.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(p.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, start=start))
with (ROOT / 'experiments/beta_anneal_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')

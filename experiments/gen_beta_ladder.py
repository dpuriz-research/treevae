#!/usr/bin/env python
"""LTN at a much heavier KL weight: beta in {10, 100, 1000}, reached by a ladder.

Base: the full-healthy factorial's study-conditioned neural LTN, exactly as
gen_beta.py (beta 2/4/8). beta multiplies both KL terms (latent u and output
residual eps). Schedule log_ladder (train_treevae.py): linear 0 -> 1 over the
usual 20-epoch warmup, then beta x10 every 100 epochs up to the target; early
stopping (patience 60) only counts from the epoch the target is reached, so
the kept model was trained at the target beta. Epoch cap 3000, seeds 0-4.

Configs:  configs/treevae/beta/s<seed>__healthy_ltn_beta<b>_ladder.json
Runs:     outputs/beta/s<seed>/healthy_ltn_beta<b>_ladder
Manifest: experiments/beta_ladder_runs.tsv
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for seed in range(5):
    base = json.loads((ROOT / f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_ltn_studyon_neural.json').read_text())
    for b in (10, 100, 1000):
        cfg = dict(base, beta=float(b), epochs=3000, beta_schedule='log_ladder', kl_warmup=20,
                   beta_ladder_epochs_per_decade=100,
                   out_dir=f'outputs/beta/s{seed}/healthy_ltn_beta{b}_ladder')
        cfg.pop('_healthy_factorial', None)
        cfg['_beta'] = dict(beta=b, base=f'full_healthy_factorial s{seed} ltn study-on neural', epochs=3000,
                            schedule='log_ladder: 0->1 over 20 epochs, then x10 per 100 epochs')
        path = ROOT / f'configs/treevae/beta/s{seed}__healthy_ltn_beta{b}_ladder.json'
        assert not path.exists(), path
        path.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(path.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, beta=b))
with (ROOT / 'experiments/beta_ladder_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')

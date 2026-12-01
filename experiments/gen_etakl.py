#!/usr/bin/env python
"""LTN with its output residual made costlier than the shared latent.

Diagnosis (diag_ltn_eta_study.py): LTN's residual eta carries most of each
sample's information and most of the study effect, while the decoder mean
mu(z) stays nearly flat, so generation (which must draw eta from one shared
Gaussian) loses both. If eta costs more than u, the study shift should move
into z -> mu(z), where the study map can reproduce it at generation.

  etakl8     eta's KL x 8 throughout (u's KL x 1)
  etaanneal  eta's KL weight 50 -> 1 linearly over the first 500 epochs

Base: the beta = 1 LTN of the pseudocount sweep (c = 0), same seeds and cap.
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
ARMS = {'etakl8': dict(eta_kl_weight=8.0), 'etaanneal': dict(eta_kl_anneal=[50.0, 500])}
rows = []
for seed in range(5):
    base = json.loads((ROOT / f'configs/treevae/pseudocount/s{seed}__healthy_ltn_pc0.json').read_text())
    base.pop('_pseudocount', None); base.pop('zero_pseudocount', None)
    for arm, knob in ARMS.items():
        cfg = dict(base, **knob, out_dir=f'outputs/etakl/s{seed}/healthy_ltn_{arm}')
        cfg['_etakl'] = dict(arm=arm, base=f'pseudocount s{seed} healthy_ltn_pc0', **knob)
        path = ROOT / f'configs/treevae/etakl/s{seed}__healthy_ltn_{arm}.json'
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(path.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, arm=arm))
with (ROOT / 'experiments/etakl_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')

#!/usr/bin/env python
"""LTN with richer latent priors as a comparison point: mixture and VampPrior.

Arms: u_prior = learned_mog (10 components) and vamp (VampPrior; 100
pseudo-inputs on the healthy cohort, 25 for single studies, whose smallest
training set has 35 rows). Everything else is copied from the existing LTN
cell each arm is compared with:
  healthy  full-healthy factorial, study-conditioned neural LTN, cap 3000
           (the converged learned-Gaussian reference is pseudocount arm c=0)
  hsingle  each of the 36 healthy studies alone, neural decoder, cap 600
  single7  the four cMD-4 studies + LifeLinesDeep, Mehta, Xie, neural, cap 600
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
ARMS = {'mog10': dict(u_prior='learned_mog', u_prior_components=10),
        'vamp': dict(u_prior='vamp')}
rows = []
def emit(base_path, setname, study, cell, seed, n_pseudo, epochs=None):
    base = json.loads((ROOT / base_path).read_text())
    for arm, kw in ARMS.items():
        cfg = dict(base, **kw, free_bits=0.0)
        if arm == 'vamp': cfg['n_pseudo'] = n_pseudo
        if epochs: cfg['epochs'] = epochs
        name = f'{cell}_{arm}'
        cfg['out_dir'] = f'outputs/richprior/{setname}/s{seed}/{study}/{name}'
        cfg['_richprior'] = dict(base=base_path, arm=arm, set=setname, study=study)
        path = ROOT / f'configs/treevae/richprior/{setname}/s{seed}__{name}.json'
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(path.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, set=setname, study=study, arm=arm))
studies = json.loads((ROOT / 'assets/healthy_single_meta.json').read_text())['studies']
for seed in range(5):
    emit(f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_ltn_studyon_neural.json', 'healthy', 'healthy', 'healthy_ltn', seed, 100, 3000)
    for st in studies:
        emit(f'configs/treevae/hsingle/cmd/s{seed}__hs_{st}_ltn_mlpdec.json', 'hsingle', st, f'hs_{st}_ltn', seed, 25)
    for ds in ('LLD', 'Mehta', 'Xie'):
        emit(f'configs/treevae/nodec/cmd/s{seed}__hh3_{ds}_ltn_mlpdec_uncond.json', 'single7', ds, f'hh3_{ds}_ltn', seed, 25)
    for ds in ('Vatanen', 'HMP', 'Yachida', 'JieZ'):
        emit(f'configs/treevae/c4nodec/cmd/s{seed}__c4_{ds}_ltn_mlpdec_uncond.json', 'single7', ds, f'c4_{ds}_ltn', seed, 25)
with (ROOT / 'experiments/richprior_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
from collections import Counter
print(len(rows), Counter(r['set'] for r in rows))

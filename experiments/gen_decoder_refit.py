#!/usr/bin/env python
"""Refit, on RCC, the held-out runs behind the deck's decoder-comparison slides.

The original checkpoints are on DSI. This reuses their exact held-out configs
(configs/treevae/holdout/{cmd,hmc}/s<seed>__sec331_100k__<cell>.json), picking
per cohort and family the covariance arm the decoder table selects (lowest
held-out prior Bray-Curtis in the covariance grid), so every deck covariance
panel can use the same debiased, normalized measure. Writes to
outputs/decoder_refit/ so the DSI layout under outputs/holdout is untouched.
"""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'experiments'))
from prepare_overleaf_mse import blocks
COHORTS = ['combined4', 'combined10', 'disease_nonnewborn', 'healthy_nonnewborn', 'hmc_qc']
FAM = {'dm': 'DM', 'dtm': 'DTM', 'ln': 'LN', 'ltn': 'LTN', 'pln': 'PLN', 'plntree': 'PLN--Tree'}
ARM = {'diagonal': 'diag', 'low-rank ($r=8$)': 'lowrank', 'full': 'full', 'GL $\\lambda=1$': 'glasso1',
       'GL $\\lambda=10$': 'glasso10', 'GL $\\lambda=100$': 'glasso100'}
grid = blocks(ROOT / 'overleaf_upload/thesis/thesis_assets/holdout/sec331_covariance_grid.tex', 2)
rows = []
for j, cohort in enumerate(COHORTS):
    loader = 'hmc' if cohort.startswith('hmc') else 'cmd'
    for fam, label in FAM.items():
        if fam in ('dm', 'dtm'):
            cell = f'{cohort}_{fam}_uzmhattn'
        else:
            arms = {a: v[j][0] for (m, (f, a)), v in grid.items() if m == 'bc' and f == label and v[j]}
            best = min(arms, key=arms.get)
            cell = f'{cohort}_{fam}_{ARM[best]}_uzmhattn'
        for seed in range(5):
            src = ROOT / f'configs/treevae/holdout/{loader}/s{seed}__sec331_100k__{cell}.json'
            cfg = json.loads(src.read_text())
            cfg['out_dir'] = f'outputs/decoder_refit/s{seed}/{cohort}/{cell}'
            cfg['_decoder_refit'] = dict(source_config=str(src.relative_to(ROOT)), family=fam, cohort=cohort)
            dst = ROOT / f'configs/treevae/decoder_refit/s{seed}__{cell}.json'
            dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(json.dumps(cfg, indent=2) + '\n')
            rows.append(dict(config=str(dst.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed,
                             cohort=cohort, family=fam, cell=cell))
with (ROOT / 'experiments/decoder_refit_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs;', sorted({r['cell'] for r in rows if r['seed'] == 0}))

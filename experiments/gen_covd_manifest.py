#!/usr/bin/env python
"""Manifest of every local run the deck's covariance panels need (cov_debiased.py).

Sections (deck slide in brackets): covnodec [Covariance Fidelity], factorial
[conditioning x decoder], sampling [stochastic vs deterministic], single
[single studies], rootdepth [root count and thresholding, every LTN cell].
The decoder-comparison and HMC slides read held-out runs that live on DSI.
"""
import csv
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rows = []
add = lambda **r: rows.append(dict(dict(mode='prior', tail_temp=1.0, tail_cutoff=1e-3,
                                         sampling='stochastic', family='', tag='prior'), **r))
tsv = lambda name: [r for r in csv.DictReader((ROOT / 'experiments' / name).open(), delimiter='\t')
                    if not r['run_dir'].startswith('#')]
for r in tsv('covariance_nodec_runs.tsv'):
    add(section='covnodec', group='covnodec', run_dir=r['run_dir'])
for r in tsv('full_healthy_factorial_runs.tsv'):
    add(section='factorial', group='healthy', run_dir=r['run_dir'], family=r['family'])
    if r['study'] == 'on' and r['decoder'] == 'neural':
        for m in ('output_mean_counts', 'direct'):
            add(section='sampling', group='healthy', run_dir=r['run_dir'], family=r['family'],
                sampling=m, tag=f'prior_{m}')
for name in ('nodec_runs.tsv', 'c4nodec_runs.tsv'):
    lines = [l for l in (ROOT / 'experiments' / name).read_text().splitlines() if not l.startswith('#')]
    for r in csv.DictReader(lines, delimiter='\t'):
        ds = r['arm'].split('/')[0]
        if ds != 'pooled':
            add(section='single', group=f'single_{ds}', run_dir=r['run_dir'])
d = pd.read_csv(ROOT / 'outputs/thesis_supplements/data/new_results_per_seed.csv', low_memory=False,
                usecols=['experiment', 'family', 'depth_arm', 'cohort', 'run_dir'])
d = d[(d.experiment == 'depth_rerun') & (d.family == 'ltn') & d.depth_arm.isin(['nreads', 'nreads1k', 'pois_batch'])]
for (run, arm, cohort) in d[['run_dir', 'depth_arm', 'cohort']].drop_duplicates().itertuples(index=False):
    add(section='rootdepth', group=f'depth_{arm}_{cohort}', run_dir=run)
    for c in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        add(section='rootdepth', group=f'depth_{arm}_{cohort}', run_dir=run, tail_temp=0.0,
            tail_cutoff=c, tag=f'prior_T0_c{c:g}')
cols = ['section', 'group', 'run_dir', 'mode', 'tail_temp', 'tail_cutoff', 'sampling', 'family', 'tag']
with (ROOT / 'experiments/covd_runs.tsv').open('w') as fh:
    w = csv.DictWriter(fh, fieldnames=cols, delimiter='\t'); w.writeheader(); w.writerows(rows)
print(pd.DataFrame(rows).section.value_counts().to_string(), '\ntotal', len(rows))

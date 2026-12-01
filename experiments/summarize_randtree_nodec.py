#!/usr/bin/env python
"""Summarize matched prior-generation comparisons; positive delta favors phylogeny."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader((ROOT / 'experiments/randtree_nodec_runs.tsv').open(), delimiter='\t'))
records = []
for row in rows:
    path = ROOT / row['run_dir'] / 'metrics_prior_test.json'
    d = json.loads(path.read_text())
    assert d['eval_split'] == 'test' and d['generation_mode'] == 'prior'
    assert d['train_seed'] == int(row['seed'])
    records.append(dict(d, run_dir=row['run_dir']))
for phylo, random in zip(rows[::2], rows[1::2]):
    assert (ROOT / phylo['run_dir'] / 'holdout_split.json').read_bytes() == (
        ROOT / random['run_dir'] / 'holdout_split.json').read_bytes()
df = pd.DataFrame(records)
assert len(df) == 40
out = ROOT / 'outputs/randtree_nodec/_aggregate'
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / 'prior_scores.csv', index=False)
summary = []
metrics = ['gen_richness_sq', 'gen_bray_curtis', 'gen_richness_rmse', 'gen_cov_offdiag', 'gen_mmd2_clr', 'gen_mmd2_prop']
for cohort, group in df.groupby('cohort'):
    for metric in metrics:
        paired = group.pivot(index='train_seed', columns='arm', values=metric)
        assert len(paired) == 5 and not paired.isna().any().any()
        # Both arms must use identical held-out real rows and MMD bandwidths.
        for key in ['n_eval_rows', 'K', 'n_batches_scored', 'gamma_clr', 'gamma_prop']:
            check = group.pivot(index='train_seed', columns='arm', values=key)
            assert np.array_equal(check.phylo.values, check.random.values), (cohort, key)
        delta = paired.random - paired.phylo
        half = 2.776445105 * delta.std(ddof=1) / np.sqrt(5)
        summary.append(dict(cohort=cohort, metric=metric, phylo_mean=paired.phylo.mean(),
            random_mean=paired.random.mean(), paired_delta_mean=delta.mean(),
            paired_delta_ci95_halfwidth=half, phylo_wins=int((delta > 0).sum()), n_pairs=5))
summ = pd.DataFrame(summary)
summ.to_csv(out / 'prior_summary.csv', index=False)
lines = ['# Nonneural LTN phylogeny versus randomized tip labels', '',
    'Prior generation only; held-out test rows, equal study weights. Lower is better.',
    'Five paired split/training seeds per cohort; one label permutation per seed.',
    'Positive random-minus-phylogeny differences favor phylogeny.',
    'Intervals summarize paired replicate variation, not independent cohorts or a formal permutation test.', '',
    '| Cohort | Metric | Phylogeny | Random | Paired delta (95% half-width) | Phylogeny wins |',
    '|---|---|---:|---:|---:|---:|']
for r in summ.itertuples():
    lines.append(f'| {r.cohort} | {r.metric} | {r.phylo_mean:.5f} | {r.random_mean:.5f} | {r.paired_delta_mean:+.5f} ± {r.paired_delta_ci95_halfwidth:.5f} | {r.phylo_wins}/5 |')
(out / 'README.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))

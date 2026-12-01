#!/usr/bin/env python
"""Recompute completed-result claims and matched high-depth threshold effects.

Reads only experiment artifacts; writes an audit snapshot under outputs/_audit.
Threshold comparisons require all five seeds for BOTH arms, separately by metric.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs/_audit/generation_20261107'
METRICS = {
    'paper': ['gen_bray_curtis', 'gt_bray_curtis', 'gen_richness_rmse'],
    'cov': ['gen_cov_offdiag'],
    'mmd': ['gen_mmd2_clr', 'gen_mmd2_prop'],
}
TCRIT = 2.776445105


def manifest(name):
    with (ROOT / f'experiments/{name}_runs.tsv').open() as fh:
        return list(csv.DictReader((l for l in fh if not l.startswith('#')), delimiter='\t'))


def read(path, seed, split, temp=1., cutoff=.001):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    assert d['eval_split'] == 'test', path
    assert int(d['holdout_seed']) == seed and int(d['train_seed']) == seed, path
    assert int(d['n_eval_rows']) == split['n_test'], path
    assert d['eval_seed'] == 0 and d['gen_floor'] == 200 and d['cap_per_batch'] == 500, path
    assert d['tail_temp'] == temp and np.isclose(d['tail_cutoff'], cutoff, rtol=1e-12, atol=0), path
    for key in METRICS[path.name.split('_')[1]]:
        assert np.isfinite(d[key]), (path, key)
    return d


def paired(df, keys, a, b, label):
    """Delta = arm b minus arm a; a positive delta favors a."""
    x = df[df.arm == a].merge(df[df.arm == b], on=keys + ['seed', 'metric'], suffixes=('_a', '_b'), validate='one_to_one')
    rows = []
    for group, sub in x.groupby(keys + ['metric']):
        if len(sub) != 5 or set(sub.seed) != set(range(5)):
            continue
        delta = sub.value_b - sub.value_a
        rows.append(dict(zip(keys + ['metric'], group)) | dict(
            comparison=label, arm_a=a, arm_b=b, mean_a=sub.value_a.mean(), mean_b=sub.value_b.mean(),
            delta_b_minus_a=delta.mean(), ci95_halfwidth=TCRIT * delta.std(ddof=1) / np.sqrt(5),
            a_wins=int((delta > 0).sum()), n_pairs=5))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    status, raw, aggregate_checks = [], {}, []
    # Verify raw files and reproduce the numeric means used in earlier replies.
    for name in ['nodec', 'detdec', 'directcomp', 'depth_rerun']:
        records = []
        rows = manifest(name)
        for r in rows:
            run = ROOT / r['run_dir']
            split = json.loads((run / 'holdout_split.json').read_text())
            for stem, metrics in METRICS.items():
                d = read(run / f'metrics_{stem}_test.json', int(r['seed']), split)
                assert d is not None, run
                for metric in metrics:
                    records.append(dict(source_run_dir=r['source_run_dir'], seed=int(r['seed']), metric=metric, value=d[metric]))
        data = pd.DataFrame(records)
        means = data.groupby(['source_run_dir', 'metric']).value.agg(['mean', 'count']).reset_index()
        assert (means['count'] == 5).all()
        old = pd.read_csv(ROOT / f'outputs/{name}/_aggregate/holdout_summary.csv')
        check = means.merge(old, on=['source_run_dir', 'metric'], suffixes=('_new', '_old'), validate='one_to_one')
        assert len(check) == len(means)
        error = float(abs(check.mean_new - check.mean_old).max())
        assert error < 1e-10, (name, error)
        aggregate_checks.append(dict(experiment=name, runs=len(rows), checked_scores=len(rows)*3,
                                     max_aggregate_error=error))
        data.to_csv(OUT / f'{name}_raw.csv', index=False)
        raw[name] = data
        print(f'{name}: verified {len(rows)*3} test-score files; means agree (max error {error:.2g})', flush=True)

    # Recover model axes from the fixed run names; do not choose winners.
    for name in ['nodec', 'detdec', 'directcomp']:
        d = raw[name]
        d['dataset'] = d.source_run_dir.str.split('/').str[2]
        d['family'] = d.source_run_dir.str.extract(r'_(dm|dtm|ln|ltn|pln|plntree)_')[0]
        d['map'] = d.source_run_dir.str.extract(r'_(uncond|linear|film|mhattn)$')[0]
        d['arm'] = d.source_run_dir.str.extract(r'_(nodec|mlpdec|detdec)_')[0]
    keys = ['dataset', 'family', 'map']
    pairs = [paired(raw['nodec'], keys, 'nodec', 'mlpdec', 'decoder-free versus neural')]
    det = raw['detdec'].copy(); det['arm'] = 'deterministic'
    stoch = raw['nodec'][raw['nodec'].arm == 'mlpdec'].copy(); stoch['arm'] = 'stochastic'
    pairs.append(paired(pd.concat([det, stoch]), keys, 'deterministic', 'stochastic', 'zero versus stochastic output residual'))
    direct = raw['directcomp'].copy(); direct['arm'] = 'direct'
    count = raw['detdec'].copy(); count['arm'] = 'count'
    pairs.append(paired(pd.concat([direct, count]), keys, 'direct', 'count', 'direct composition versus count draw'))
    pd.concat(pairs).to_csv(OUT / 'decoder_paired_comparisons.csv', index=False)

    records = []
    for r in manifest('depth_hi'):
        cfg = json.loads((ROOT / r['config']).read_text())
        run = ROOT / r['run_dir']; split = json.loads((run / 'holdout_split.json').read_text())
        seed = int(r['seed']); depth = int(cfg['count_depth']); cohort = run.parent.name
        family = run.name[len(cohort)+1:].split('_')[0]
        conditions = [(0., 1., .001, '')] + [
            (float(t), 0., float(t)/depth, f'_T0_c{float(t)/depth:g}') for t in cfg['_depth_hi']['thresholds_reads']]
        for threshold, temp, cutoff, suffix in conditions:
            for stem, metrics in METRICS.items():
                d = read(run / f'metrics_{stem}_test{suffix}.json', seed, split, temp, cutoff)
                status.append(dict(stem=stem, threshold=threshold, present=d is not None))
                if d is None:
                    continue
                for metric in metrics:
                    records.append(dict(cohort=cohort, family=family, depth=depth, seed=seed,
                                        arm=threshold, metric=metric, value=d[metric]))
    threshold = pd.DataFrame(records)
    threshold.to_csv(OUT / 'threshold_raw.csv', index=False)
    status = pd.DataFrame(status).groupby(['threshold', 'stem']).present.agg(['sum', 'count']).reset_index()
    status.to_csv(OUT / 'threshold_coverage.csv', index=False)
    deltas = pd.concat([paired(threshold, ['cohort', 'family', 'depth'], 0., t,
                              f'no threshold versus {t:g} nominal reads') for t in (10., 100., 1000.)])
    deltas.to_csv(OUT / 'threshold_paired_comparisons.csv', index=False)
    print('\nThreshold score coverage:'); print(status.to_string(index=False))
    means = threshold.groupby(['cohort', 'family', 'depth', 'arm', 'metric']).value.agg(['mean', 'std', 'count']).reset_index()
    means[means['count'] == 5].to_csv(OUT / 'threshold_complete_cell_means.csv', index=False)
    # Equal weight to complete five-seed cells; report cell counts with every mean.
    display = deltas.groupby(['family', 'arm_b', 'metric']).agg(
        baseline=('mean_a', 'mean'), threshold=('mean_b', 'mean'), n_cells=('mean_a', 'size'),
        threshold_better=('delta_b_minus_a', lambda x: int((x < 0).sum()))).reset_index()
    display.to_csv(OUT / 'threshold_overview.csv', index=False)
    print('\nThreshold effects (matched complete five-seed cells):')
    print(display[display.metric.isin(['gen_richness_rmse','gen_bray_curtis','gen_mmd2_clr'])].to_string(index=False))
    (OUT / 'validation.json').write_text(json.dumps(dict(aggregate_checks=aggregate_checks,
        threshold_expected_runs=480, threshold_expected_scoring_conditions=1920,
        baseline_100k_original_score_files=sum(1 for p in (ROOT/'outputs/holdout/_mean/sec331_100k').rglob('metrics_paper.json'))), indent=2)+'\n')
    print(f'\nAudit snapshot: {OUT}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""Validate score artifacts and add the new experiment results to Overleaf.

Richness MSE and RMSE are read at replicate level, before any averaging.
The full per-seed supplement retains every available scoring condition; tables
use fixed, stated subsets and never choose a winner on the new test scores.
"""
from __future__ import annotations

import csv
import ast
import hashlib
import json
import math
import re
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / 'overleaf_upload/thesis'
ASSETS = DEST / 'thesis_assets'
DATA = ROOT / 'outputs/thesis_supplements/data'
SWEEPS = ['uncond', 'nodec', 'hsingle', 'detdec', 'directcomp', 'randtree', 'depth_rerun', 'depth_hi', 'depth_lo']
LO_ARM = {1_000: 'N1k', 100_000: 'N100k'}
FAMILIES = ['dm', 'dtm', 'ln', 'ltn', 'pln', 'plntree']
FAM = dict(dm='DM', dtm='DTM', ln='LN', ltn='LTN', pln='PLN', plntree='PLN--Tree')
COHORT = dict(combined4='cMD--4', combined10='cMD--10', disease_nonnewborn='Disease',
              healthy_nonnewborn='Healthy', LLD='LifeLinesDeep', Mehta='Mehta', Xie='Xie', pooled='Pooled',
              Vatanen='Vatanen', HMP='HMP', Yachida='Yachida', JieZ='JieZ')
MODEL = dict(dm_flat='dm', dm_tree='dtm', flat='ln', tree='ltn', pln='pln', pln_tree='plntree')
GEN = ['gen_bray_curtis', 'gen_richness_mse', 'gen_richness_rmse', 'gen_cov_offdiag', 'gen_mmd2_clr']
METRIC_LABEL = ['Bray--Curtis', r'\shortstack{Richness\\MSE}', r'\shortstack{Richness\\RMSE}', '$F$', 'CLR-MMD$^2$']
TCRIT = 2.776445105


def read_manifest(name):
    with (ROOT / f'experiments/{name}_runs.tsv').open() as fh:
        return list(csv.DictReader((l for l in fh if not l.startswith('#')), delimiter='\t'))


def parse_axes(name, row, cfg):
    run = Path(row['run_dir'])
    family = MODEL[cfg['model']]
    cohort = run.parent.name
    variant = cfg.get('decoder', 'mlp')
    uz = 'unconditional' if cfg.get('unconditional_sn') else cfg.get('uz_type', '')
    arm = ''
    if name in ('nodec', 'hsingle'):
        variant = 'decoder-free' if cfg.get('decoder') == 'none' else 'neural'
    elif name == 'detdec':
        variant = 'zero residual + counts'
    elif name == 'directcomp':
        variant = 'zero residual + direct'
    elif name == 'randtree':
        variant = cfg['_randtree']['arm']
    elif name == 'uncond':
        variant = 'unconditional'
    elif name == 'depth_rerun':
        arm = cfg['_depth_rerun']['arm']; variant = arm
    elif name == 'depth_hi':
        arm = cfg['_depth_hi']['arm']; variant = arm
    elif name == 'depth_lo':
        # depth_lo configs inherit a stale _depth_hi block from their N1m source
        arm = LO_ARM[int(cfg['count_depth'])]; variant = arm
    return dict(cohort=cohort, family=family, variant=variant, uz=uz, depth_arm=arm)


def collect():
    records, sources, coverage = [], [], []
    for name in SWEEPS:
        rows = read_manifest(name)
        suites = ['prior'] if name == 'randtree' else ['paper', 'cov', 'mmd']
        for row in rows:
            run = ROOT / row['run_dir']; config_bytes=(ROOT / row['config']).read_bytes()
            cfg = json.loads(config_bytes)
            if not (run / 'holdout_split.json').exists():
                continue   # not trained yet: no scores, shown as dashes
            split = json.loads((run / 'holdout_split.json').read_text())
            paths = {}
            for suite in suites:
                for path in run.glob(f'metrics_{suite}_test*.json'):
                    suffix = path.stem[len(f'metrics_{suite}_test'):]
                    paths.setdefault(suffix, {})[suite] = path
            # A missing suite never removes the other available metrics.
            for suffix, files in sorted(paths.items()):
                record = dict(experiment=name, run_dir=row['run_dir'], source_run_dir=row['source_run_dir'],
                              seed=int(row['seed']), condition=suffix or 'baseline',
                              config=row['config'], config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                              split_hash=split['test_ids_sha1'], count_depth=str(cfg['count_depth']),
                              **parse_axes(name, row, cfg))
                record['score_suites_complete']=all(s in files for s in suites)
                for key in ['u_prior','latent_dim','hidden','n_layers','lr','epochs','patience',
                            'beta','kl_warmup','psi_cov','logit_cov','phi_cov','chain_cov','glasso_lambda']:
                    if key in cfg: record['config_'+key]=cfg[key]
                coverage_row=dict(experiment=name, run_dir=row['run_dir'], condition=suffix or 'baseline',
                                  **{s: s in files for s in suites})
                for suite, path in files.items():
                    try:
                        payload = path.read_bytes()
                        score = json.loads(payload)
                    except (json.JSONDecodeError,OSError):
                        record['score_suites_complete']=False
                        coverage_row[suite]=False
                        continue
                    assert score['eval_split'] == 'test', path
                    assert int(score['train_seed']) == record['seed'], path
                    assert int(score['holdout_seed']) == record['seed'], path
                    assert score['n_eval_rows'] == split['n_test'], path
                    if suite != 'prior':
                        assert score['eval_seed'] == 0 and score['cap_per_batch'] == 500, path
                    if suite == 'cov': assert score['cov_measure'] == 'offdiag_frobenius_proportions', path
                    if suite == 'mmd': assert score['mmd_measure'] == 'rbf_mmd2_unbiased', path
                    for key, value in score.items():
                        if key.startswith(('gen_', 'gt_', 'acc_', 'batch_retained_', 'phe_')):
                            if key.endswith('_rmse'):
                                sq = score.get(key[:-5] + '_sq')
                                if sq is not None: assert math.isclose(value*value, sq, rel_tol=1e-9, abs_tol=1e-8), path
                            if isinstance(value, (int, float)) and not isinstance(value, bool):
                                if not np.isfinite(value): continue
                                k = key.replace('_richness_sq', '_richness_mse')
                                record[k] = value
                    for key in ['n_batches_scored','n_eval_rows','K','tail_temp','tail_cutoff',
                                'eval_seed','gen_floor','cap_per_batch','m_draws','min_batch_n',
                                'holdout_test_frac','gamma_clr','gamma_prop','clr_eps','mmd_cap',
                                'cov_measure','mmd_measure']:
                        if key in score:
                            if key in record: assert record[key] == score[key], (path, key)
                            record[key] = score[key]
                    sources.append(dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(payload).hexdigest()))
                if name == 'randtree':
                    record['tail_temp'], record['tail_cutoff'] = 1., .001
                records.append(record)
                coverage.append(coverage_row)
        print(f'{name}: {len(rows)} runs collected', flush=True)
    df = pd.DataFrame(records)
    assert not df.duplicated(['experiment', 'run_dir', 'condition']).any()
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA / 'new_results_per_seed.csv', index=False)
    id_cols = ['experiment','source_run_dir','cohort','family','variant','uz','depth_arm','condition','count_depth']
    metrics = [c for c in df if c.startswith(('gen_','gt_','acc_','phe_','batch_retained_'))]
    summary = df.groupby(id_cols, dropna=False)[metrics].agg(['mean','std','count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    for metric in metrics:
        count=summary[metric+'_count']
        summary[metric+'_ci95_halfwidth']=TCRIT*summary[metric+'_std']/np.sqrt(count.where(count==5))
    summary.reset_index().to_csv(DATA / 'new_results_summary.csv', index=False)
    pd.DataFrame(coverage).to_csv(DATA / 'new_results_coverage.csv', index=False)
    (DATA / 'new_results_provenance.json').write_text(json.dumps(dict(
        generated_utc=datetime.now(timezone.utc).isoformat(), metric='richness MSE (squared taxa) and RMSE (taxa)',
        source_metric='per-replicate gen_richness_sq / gt_richness_sq and *_richness_rmse',
        seed_aggregation='separate arithmetic means of replicate MSE and replicate RMSE; neither is obtained by transforming the aggregated other metric',
        score_files=len(sources), sources=sources), indent=2)+'\n')
    return df, len(sources)


def short_num(v, metric):
    digits = 1 if 'richness_mse' in metric else 2 if 'richness_rmse' in metric else 4
    return f'{v:.{digits}f}'


def value(group, metric, expected=1, intervals=True):
    have = group.dropna(subset=[metric]) if metric in group else group.iloc[:0]
    counts = have.groupby('seed').size()
    if len(counts) != 5 or not (counts == expected).all():
        return '---'
    per_seed = have.groupby('seed')[metric].mean()
    mean, sd = per_seed.mean(), per_seed.std(ddof=1)
    text = short_num(mean, metric)
    if intervals:
        half = TCRIT * sd / np.sqrt(5)
        digits = 1 if 'richness_mse' in metric else 2 if 'richness_rmse' in metric else 4
        units = round(half * 10**digits)
        interval = str(units) if units < 10**digits else f'{half:.{digits}f}'
        text += f'({interval})'
    return text


def table(filename, title, caption, label, headers, rows, spec):
    n = len(headers)
    text = [r'% Generated from validated per-seed scores; metric scales and coverage are stated in the caption.',
            r'{\scriptsize', r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{1.1}',
            r'\begin{longtable}{@{}'+spec+r'@{}}',
            r'\caption['+title+']{'+caption+r'}\label{'+label+r'}\\',
            r'\toprule', ' & '.join(headers)+r' \\', r'\midrule', r'\endfirsthead',
            r'\multicolumn{'+str(n)+r'}{c}{\tablename\ \thetable\ continued}\\',
            r'\toprule', ' & '.join(headers)+r' \\', r'\midrule', r'\endhead',
            r'\midrule\multicolumn{'+str(n)+r'}{r}{\footnotesize continued}\\', r'\endfoot',
            r'\bottomrule', r'\endlastfoot']
    text += [' & '.join(row)+r' \\' for row in rows]
    text += [r'\end{longtable}', '}']
    from thesis_editorial import clean_caption
    (ASSETS/filename).write_text(clean_caption('\n'.join(text)+'\n',filename))


NOTE = (r'Lower is better. Richness MSE is in squared taxa and RMSE in taxa; '
        r'each is averaged separately at replicate level. Entries are means over five seeds; '
        r'parentheses give descriptive 95\% $t$-interval half-widths in units of the last digit '
        r'(written explicitly when at least one). Dashes indicate incomplete five-seed metric coverage. ')


def render(df):
    from render_overleaf_matrices import render_all
    render_all(df,allow_incomplete=True)


def paired_contrasts(df):
    """Per-setting paired effects; positive b-minus-a differences favor arm a."""
    baseline=df[df.condition=='baseline']
    metrics=GEN+['gen_mmd2_prop','gt_bray_curtis','gt_richness_mse','gt_richness_rmse']
    records=[]
    def compare(a,b,keys,label):
        joined=a.merge(b,on=keys+['seed'],suffixes=('_a','_b'),validate='one_to_one')
        for identity,group in joined.groupby(keys,dropna=False):
            identity=identity if isinstance(identity,tuple) else (identity,)
            for metric in metrics:
                values=group[[metric+'_a',metric+'_b']].dropna()
                if len(values)!=5: continue
                delta=values[metric+'_b']-values[metric+'_a']
                records.append(dict(zip(keys,identity)) | dict(comparison=label,metric=metric,n_pairs=5,
                    mean_a=values[metric+'_a'].mean(),mean_b=values[metric+'_b'].mean(),
                    delta_b_minus_a=delta.mean(),delta_ci95_halfwidth=TCRIT*delta.std(ddof=1)/np.sqrt(5),
                    a_wins=int((delta>0).sum())))
    keys=['cohort','family','uz']
    node=baseline[baseline.experiment=='nodec']
    compare(node[node.variant=='decoder-free'],node[node.variant=='neural'],keys,
            'decoder-free (a) versus neural decoder (b)')
    compare(baseline[baseline.experiment=='detdec'],
            node[(node.variant=='neural')&node.family.isin(['ln','ltn','pln'])],keys,
            'zero residual (a) versus stochastic output residual (b)')
    compare(baseline[baseline.experiment=='directcomp'],baseline[baseline.experiment=='detdec'],keys,
            'direct compositions (a) versus count draw (b)')
    tree=baseline[baseline.experiment=='randtree']
    compare(tree[tree.variant=='phylo'],tree[tree.variant=='random'],keys,
            'phylogenetic labels (a) versus randomized labels (b)')
    depth=baseline[baseline.experiment=='depth_rerun'].copy()
    depth['source_cell']=depth.source_run_dir.str.split('/').map(lambda p:'/'.join(p[3:]))
    for arm in ['nreads','pois_global','pois_batch']:
        compare(depth[depth.depth_arm=='nreads1k'],depth[depth.depth_arm==arm],
                ['cohort','family','source_cell'],'scaled empirical (a) versus '+arm+' (b)')
    for experiment in ['depth_hi','detdec','directcomp']:
        group=df[df.experiment==experiment]
        cutoffs=[10.,100.,1000.] if experiment=='depth_hi' else [.0001,.001,.01]
        amount=group.tail_cutoff*pd.to_numeric(group.count_depth) if experiment=='depth_hi' else group.tail_cutoff
        for cutoff in cutoffs:
            calibrated=group[(group.tail_temp==0)&np.isclose(amount,cutoff)]
            compare(group[group.condition=='baseline'],calibrated,
                    ['cohort','family','uz','depth_arm','source_run_dir'],
                    experiment+f': no threshold (a) versus {cutoff:g} (b)')
    group=df[df.experiment=='depth_hi']
    for cutoff in [.000001,.00001,.0001,.001,.01]:
        calibrated=group[(group.tail_temp==0)&np.isclose(group.tail_cutoff,cutoff)]
        compare(group[group.condition=='baseline'],calibrated,
                ['cohort','family','uz','depth_arm','source_run_dir'],
                f'depth_hi fixed probability: no threshold (a) versus c={cutoff:g} (b)')
    group=df[(df.experiment=='depth_rerun')&df.depth_arm.isin(['nreads','nreads1k','pois_batch'])]
    for cutoff in [1e-6,1e-5,1e-4,1e-3,1e-2]:
        calibrated=group[(group.tail_temp==0)&np.isclose(group.tail_cutoff,cutoff,rtol=1e-10,atol=1e-14)]
        compare(group[group.condition=='baseline'],calibrated,
                ['cohort','family','uz','depth_arm','source_run_dir'],
                f'root policy fixed probability: no threshold (a) versus c={cutoff:g} (b)')
    pd.DataFrame(records).to_csv(DATA/'new_results_paired_contrasts.csv',index=False)


def main():
    df,n=collect();render(df);paired_contrasts(df)
    print(f'Validated {n} score files; wrote tables and complete score supplement to {DEST}',flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python
"""Audit and package the completed, separately scored three-seed no-z pilots."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from render_overleaf_new_results import ROOT, DATA, FAM, table

TCRIT3 = 4.302652729911275


def cell_value(group, metric):
    values = group[metric].dropna()
    assert len(values) == 3, (metric, len(values))
    half = TCRIT3 * values.std(ddof=1) / np.sqrt(3)
    return f'{values.mean():.4f} $\\pm$ {half:.4f}'


def main():
    configs = (ROOT/'configs/treevae/noz_mini/_all.txt').read_text().splitlines()
    records, sources, split_hashes = [], [], {}
    for config in configs:
        cfg_path = ROOT/config
        cfg = json.loads(cfg_path.read_text())
        run = ROOT/cfg['out_dir']
        assert (run/'best_model.pt').exists(), run
        score_path = run/'metrics_noz.json'
        payload = score_path.read_bytes()
        score = json.loads(payload)
        split = json.loads((run/'holdout_split.json').read_text())
        assert score['seed'] == cfg['train_seed'] == split['seed'] == split['train_seed']
        assert split['test_frac'] == cfg['holdout']['test_frac'] == .3
        assert score['unconditional'] == cfg['unconditional_sn']
        assert score['model'] == cfg['model']
        assert score['run_dir'] == cfg['out_dir']
        assert score['n_batches'] == (1 if score['cohort_arm'] == 'lld_noz' else 5)
        assert split['n_rows'] == (1135 if score['cohort_arm'] == 'lld_noz' else 2776)
        key = (score['cohort_arm'], score['seed'])
        previous = split_hashes.setdefault(key, split['test_ids_sha1'])
        assert previous == split['test_ids_sha1']
        for metric in ['gen_F', 'gt_F', 'gen_F_rel', 'gen_F_floor',
                       'base_zero_cov', 'base_colperm', 'base_train_rows']:
            assert math.isfinite(score[metric]), (score_path, metric)
        records.append(score | dict(config=config,
            config_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
            test_ids_sha1=split['test_ids_sha1'], n_test=split['n_test'],
            latent_dim=cfg['latent_dim'], count_depth=cfg['count_depth']))
        sources.append(dict(path=str(score_path.relative_to(ROOT)),
                            sha256=hashlib.sha256(payload).hexdigest()))
    for seed in range(3):
        assert split_hashes['west5_noz',seed] == split_hashes['west5_z',seed]
    df = pd.DataFrame(records)
    assert len(df) == 135 and not df.duplicated(['cohort_arm','cell','seed']).any()
    assert (df.groupby(['cohort_arm','cell']).size() == 3).all()
    metrics = [c for c in df.select_dtypes(include='number') if c not in ['seed','latent_dim']]
    summary = df.groupby(['cohort_arm','cell'])[metrics].agg(['mean','std','count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(DATA/'noz_mini_summary.csv', index=False)
    df.to_csv(DATA/'noz_mini_per_seed.csv', index=False)
    existing = pd.read_csv(ROOT/'outputs/noz_mini/_summary_mean.csv').set_index(['cohort_arm','cell'])
    maximum_error = 0.
    for metric in ['gen_F','gen_F_rel','gt_F','pooled_gen_F','kl_u','kl_eps']:
        delta = (summary[metric+'_mean'] - existing[metric]).dropna().abs()
        maximum_error = max(maximum_error, float(delta.max()))
    assert maximum_error < 1e-12

    pair = df[df.cohort_arm=='west5_noz'].merge(df[df.cohort_arm=='west5_z'],
        on=['cell','seed'], suffixes=('_a','_b'), validate='one_to_one')
    contrasts = []
    for cell, group in pair.groupby('cell'):
        for metric in ['gen_F','gt_F','pooled_gen_F','gen_F_rel']:
            delta = group[metric+'_b'] - group[metric+'_a']
            contrasts.append(dict(cell=cell, metric=metric, n_pairs=3,
                arm_a='no study residual', arm_b='mhattn study residual',
                mean_a=group[metric+'_a'].mean(), mean_b=group[metric+'_b'].mean(),
                delta_b_minus_a=delta.mean(),
                delta_ci95_halfwidth=TCRIT3*delta.std(ddof=1)/np.sqrt(3),
                a_wins=int((delta>0).sum())))
    pd.DataFrame(contrasts).to_csv(DATA/'noz_mini_paired_contrasts.csv', index=False)

    from render_overleaf_matrices import render_noz
    render_noz(df)

    report = dict(score_files=135, n_seeds=3, cells=45,
        config_seed_split_checks=True, matched_west5_test_id_hashes=True,
        aggregate_max_absolute_error=maximum_error,
        protocol_review='experiments/score_noz_mini.py loads held-out test rows through require_holdout=True; neural decoders remain; no BC/richness/MMD scores exist for this covariance-only pilot.',
        sources=sources)
    (DATA/'noz_mini_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Validated 135 no-z covariance score files; aggregate maximum error {maximum_error:.3g}')
    for arm in ['lld_noz','west5_noz','west5_z']:
        group=df[(df.cohort_arm==arm)&(df.cell=='ltn_lowrank')]
        print(arm,group[['gen_F','gt_F','pooled_gen_F','base_train_rows']].mean().to_dict())


if __name__=='__main__':
    main()

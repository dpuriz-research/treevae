#!/usr/bin/env python
"""Reproduce the requested section 3.3.2/3.3.3/3.3.5 latent diagnostics."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path
import runpy
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs/thesis_latent_20261110'
FIGURES = OUT / 'figures'
ASSETS = ROOT / 'overleaf_upload/thesis/thesis_assets'


def plan():
    cases = []
    for weight in [1, 10]:
        cases.append(dict(stem=f'latent_uz_lambda{weight}', section='3.3.2',
            title=f'Healthy cohort (36 studies): residual penalty lambda_z = {weight}, beta = 1',
            dtm=f'outputs/thesis_rcc_restore/s0/sec331_100k_latent/healthy_nonnewborn/healthy_nonnewborn_dtm_mrvi{weight}',
            ltn=f'outputs/thesis_latent_20261110/ltn_mrvi{weight}'))
    for prior, group, arm, title in [
        ('dirichlet', 'sec331_100k_dirichlet10', 'udirlearn10', 'learned Dirichlet prior (10 coordinates), beta = 1'),
        ('mog', 'sec331_100k_latent', 'umog10', 'learned Gaussian mixture prior (10 components), beta = 1')]:
        cases.append(dict(stem=f'latent_uz_prior_{prior}', section='3.3.3',
            title='Healthy cohort (36 studies): ' + title,
            dtm=f'outputs/thesis_rcc_restore/s0/{group}/healthy_nonnewborn/healthy_nonnewborn_dtm_{arm}',
            ltn=f'outputs/thesis_latent_20261110/ltn_{arm}'))
    selections = json.loads((OUT / 'beta_figure_selection.json').read_text())
    author_choice = ROOT / 'outputs/section4_beta100to10_20261111/selection.json'
    if author_choice.exists():
        selections['gaussian'] = json.loads(author_choice.read_text())
    for prior, label in [('gaussian', 'Gaussian'), ('mog10', 'MoG(10)'), ('dirichlet', 'Dirichlet')]:
        choice = selections[prior]
        ltn = choice['source_runs']['0'] if prior == 'gaussian' else choice['run_dir']
        dtm = ('outputs/full_healthy_factorial/s0/healthy_dtm_studyon_neural' if prior == 'gaussian'
               else f'outputs/beta_prior_sweep/s0/{prior}__dtm__base')
        cases.append(dict(stem=f'latent_uz_beta_{prior}', section='3.3.5',
            title=f'Healthy cohort (36 studies): {label} prior, LTN beta {choice["start"]:g} to {choice["target"]:g}',
            dtm=dtm, ltn=ltn, selection=choice))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='', help='Comma-separated figure stems')
    a = ap.parse_args()
    cases = plan()
    full_plan = list(cases)
    if a.only:
        wanted = set(a.only.split(','))
        cases = [c for c in cases if c['stem'] in wanted]
        assert len(cases) == len(wanted)
    # Check all inputs before generating or copying any figure.
    for case in cases:
        for family in ['dtm', 'ltn']:
            assert (ROOT / case[family] / 'best_model.pt').exists(), case[family]
    cache = OrderedDict()
    for case in cases:
        print('Figure:', case['stem'], flush=True)
        sys.argv = [str(ROOT / 'experiments/plot_latent_posterior_vs_prior.py'),
                    '--models', f'DTM::{case["dtm"]};LTN::{case["ltn"]}',
                    '--out-dir', str(FIGURES), '--stem', case['stem'], '--title', case['title']]
        runpy.run_path(sys.argv[0], init_globals={'SHARED_BUNDLE_CACHE': cache}, run_name='__main__')
        for suffix in ['.pdf', '.png', '.csv', '.json']:
            source = FIGURES / (case['stem'] + '_s0' + suffix)
            target = ASSETS / (case['stem'] + suffix)
            shutil.copy2(source, target)
    (OUT / 'figure_plan.json').write_text(json.dumps(full_plan, indent=2) + '\n')
    data = ASSETS / 'data'
    data.mkdir(exist_ok=True)
    for name in ['beta_figure_selection.json', 'beta_figure_ranking.json']:
        shutil.copy2(OUT / name, data / ('latent_' + name))


if __name__ == '__main__':
    main()

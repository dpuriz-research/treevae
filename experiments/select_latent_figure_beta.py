#!/usr/bin/env python
"""Select illustrative LTN checkpoints using validation, with explicit coverage.

Reuse the completed Gaussian selection. Complete only missing validation
scores for fitted richer-prior checkpoints. Rank schedules on a common set of
seeds within each prior so partially scored arms do not gain an advantage.
This does not refit models or change the thesis beta results table.
"""
import argparse
import csv
import json
import logging
from collections import OrderedDict, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
OUT = ROOT / 'outputs/thesis_latent_20261110'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--complete-validation', action='store_true')
    a = ap.parse_args()
    rows = list(csv.DictReader((ROOT / 'experiments/beta_prior_sweep_runs.tsv').open(), delimiter='\t'))
    rows = [r for r in rows if r['family'] == 'ltn']
    eligible_seeds = {}
    for prior in ['mog10', 'dirichlet']:
        arms = {r['schedule_arm'] for r in rows if r['prior'] == prior}
        eligible_seeds[prior] = [s for s in range(5) if all(
            any(r['prior'] == prior and r['schedule_arm'] == arm and int(r['seed']) == s
                and (ROOT / r['run_dir'] / 'best_model.pt').exists() for r in rows)
            for arm in arms)]
    if a.complete_validation:
        import torch
        from score_thesis_completion import validation
        from thesis_completion_data import atomic_json
        torch.set_num_threads(1)
        cache = OrderedDict()
        for r in rows:
            if int(r['seed']) not in eligible_seeds[r['prior']]:
                continue
            run = ROOT / r['run_dir']
            dest = run / 'metrics_beta_validation.json'
            # This trainer writes best_model.pt atomically, after the complete
            # history. Lean runs deliberately omit the final model.pt archive.
            if dest.exists() or not (run / 'best_model.pt').exists() or not (run / 'training_history.csv').exists():
                continue
            print('Validation:', r['prior'], r['schedule_arm'], 'seed', r['seed'], flush=True)
            result = validation(run, cache)
            if not dest.exists():
                atomic_json(dest, result)

    gaussian = json.loads((ROOT / 'outputs/thesis_completion_20261110/beta_selection.json').read_text())
    selections = {'gaussian': gaussian}
    ranking = []
    for prior in ['mog10', 'dirichlet']:
        grouped = defaultdict(dict)
        for r in rows:
            if r['prior'] == prior:
                grouped[r['schedule_arm']][int(r['seed'])] = r
        common = set(range(5))
        for arm, seeds in grouped.items():
            common &= {s for s, r in seeds.items()
                       if (ROOT / r['run_dir'] / 'metrics_beta_validation.json').exists()}
        assert common and 0 in common, f'No common scored seed 0 for {prior}'
        candidates = []
        for arm, seeds in grouped.items():
            scores = [json.loads((ROOT / seeds[s]['run_dir'] / 'metrics_beta_validation.json').read_text())
                      for s in sorted(common)]
            assert all(d['eval_split'] == 'validation' for d in scores)
            r = seeds[0]
            mean = sum(d['bc'] for d in scores) / len(scores)
            record = dict(prior=prior, arm=arm, validation_bc=mean, seeds=sorted(common),
                          candidate_schedules=len(grouped), run_dir=r['run_dir'],
                          start=float(r['start']), target=float(r['target']),
                          hold_epochs=int(r['hold_epochs']),
                          epochs_per_decade=int(r['epochs_per_decade']),
                          config=r['config'], per_seed_validation_bc={str(s): d['bc'] for s, d in zip(sorted(common), scores)})
            candidates.append(record)
        best = min(candidates, key=lambda r: (r['validation_bc'], r['arm']))
        best['selection_status'] = 'complete' if len(common) == 5 else 'provisional'
        best['objective'] = 'Lowest mean validation prior Bray-Curtis energy on common completed seeds'
        best['limitation'] = 'Exploratory schedule search; this is the best observed setting, not a proven global optimum.'
        selections[prior] = best
        ranking += candidates
    OUT.mkdir(exist_ok=True)
    (OUT / 'beta_figure_selection.json').write_text(json.dumps(selections, indent=2) + '\n')
    (OUT / 'beta_figure_ranking.json').write_text(json.dumps(ranking, indent=2) + '\n')
    for prior, s in selections.items():
        print(prior, s['arm'], s['validation_bc'], s.get('seeds', list(range(5))), flush=True)


if __name__ == '__main__':
    main()

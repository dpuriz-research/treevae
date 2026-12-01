#!/usr/bin/env python
"""Audit the complete fixed-probability depth/threshold/likelihood score grid."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
CUTOFFS=(0.,.000001,.00001,.0001,.001,.01)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--require-complete',action='store_true')
    parser.add_argument('--write-manifest',action='store_true')
    args=parser.parse_args()
    path=ROOT/'experiments/depth_hi_runs.tsv'
    rows=list(csv.DictReader((l for l in path.open() if not l.startswith('#')),delimiter='\t'))
    assert len(rows)==480
    if args.write_manifest:
        with (ROOT/'experiments/depth_probability_runs.tsv').open('w') as out:
            out.write('# Fixed probability hard thresholds on completed depth_hi checkpoints; no fitting.\n')
            writer=csv.DictWriter(out,delimiter='\t',fieldnames=list(rows[0]));writer.writeheader()
            for row in rows:
                row=row.copy()
                row['tags']=','.join(['depth_probability',row['arm']]+[f'temp_T0_c{c:g}' for c in CUTOFFS[1:]])
                writer.writerow(row)
    coverage=[]; complete=Counter();model_count=0
    for row in rows:
        run=ROOT/row['run_dir'];config=json.loads((ROOT/row['config']).read_text())
        split=json.loads((run/'holdout_split.json').read_text())
        model_count+=int((run/'best_model.pt').exists())
        for cutoff in CUTOFFS:
            suffix='' if cutoff==0 else f'_T0_c{cutoff:g}'
            record=dict(run_dir=row['run_dir'],cohort=run.parent.name,depth=int(config['count_depth']),
                        model=config['model'],seed=int(row['seed']),probability_cutoff=cutoff)
            for suite in ['paper','cov','mmd']:
                path=run/f'metrics_{suite}_test{suffix}.json'
                record[suite]=path.exists()
                if path.exists():
                    try:score=json.loads(path.read_text())
                    except (OSError,json.JSONDecodeError):
                        record[suite]=False
                        continue
                    assert score['eval_split']=='test' and score['n_eval_rows']==split['n_test'],path
                    assert score['train_seed']==score['holdout_seed']==int(row['seed']),path
                    assert score['tail_temp']==(1. if cutoff==0 else 0.),path
                    if cutoff:assert math.isclose(score['tail_cutoff'],cutoff,rel_tol=1e-12),path
                    metric={'paper':'gen_richness_sq','cov':'gen_cov_offdiag','mmd':'gen_mmd2_clr'}[suite]
                    assert math.isfinite(score[metric]),path
                    complete[cutoff,suite]+=1
            coverage.append(record)
    out=ROOT/'outputs/_audit/depth_probability_20261107';out.mkdir(exist_ok=True)
    with (out/'coverage.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(coverage[0]));writer.writeheader();writer.writerows(coverage)
    print(f'Trained checkpoints: {model_count}/480')
    for cutoff in CUTOFFS:
        print(f'c={cutoff:g}: '+', '.join(f'{s} {complete[cutoff,s]}/480' for s in ['paper','cov','mmd']))
    assert len(coverage)==4*6*6*4*5
    if args.require_complete:
        assert model_count==480 and all(complete[c,s]==480 for c in CUTOFFS for s in ['paper','cov','mmd']), 'Incomplete scoring grid'
        print('COMPLETE: 4 depths x 6 cutoff settings x 6 likelihoods x 4 cohorts x 5 seeds = 2,880 scored conditions')


if __name__=='__main__':main()

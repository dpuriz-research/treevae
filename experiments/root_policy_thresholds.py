#!/usr/bin/env python
"""Full fixed-probability sweeps over observed/scaled/batch-Poisson depth policies."""
from __future__ import annotations
import argparse,csv,json,math
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
ARMS=('nreads','nreads1k','pois_batch')
CUTOFFS=(0.,1e-6,1e-5,1e-4,1e-3,1e-2)


def main():
    p=argparse.ArgumentParser();p.add_argument('--write-manifest',action='store_true');p.add_argument('--require-complete',action='store_true');a=p.parse_args()
    with (ROOT/'experiments/depth_rerun_runs.tsv').open() as f:
        rows=[r for r in csv.DictReader((l for l in f if not l.startswith('#')),delimiter='\t') if r['arm'] in ARMS]
    assert len(rows)==6060
    if a.write_manifest:
        with (ROOT/'experiments/root_probability_runs.tsv').open('w') as out:
            out.write('# All 404 original settings x 3 depth policies x 5 seeds; fixed-probability hard cutoffs.\n')
            w=csv.DictWriter(out,fieldnames=list(rows[0]),delimiter='\t');w.writeheader()
            for row in rows:
                r=row.copy();r['tags']=','.join(['root_probability',r['arm']]+[f'temp_T0_c{c:g}' for c in CUTOFFS[1:]])
                w.writerow(r)
    counts=Counter();trained=0;coverage=[]
    for r in rows:
        run=ROOT/r['run_dir'];trained+=int((run/'best_model.pt').exists())
        split=json.loads((run/'holdout_split.json').read_text())
        for c in CUTOFFS:
            suffix='' if c==0 else f'_T0_c{c:g}'
            record=dict(run_dir=r['run_dir'],policy=r['arm'],seed=r['seed'],probability_cutoff=c)
            for suite in ['paper','cov','mmd']:
                path=run/f'metrics_{suite}_test{suffix}.json';valid=False
                if path.exists():
                    try:score=json.loads(path.read_text())
                    except (OSError,json.JSONDecodeError):score=None
                    if score is not None:
                        assert score['eval_split']=='test' and score['n_eval_rows']==split['n_test'],path
                        assert score['train_seed']==score['holdout_seed']==int(r['seed']),path
                        assert score['tail_temp']==(1. if c==0 else 0.),path
                        if c:assert math.isclose(score['tail_cutoff'],c,rel_tol=1e-12),path
                        metric={'paper':'gen_richness_sq','cov':'gen_cov_offdiag','mmd':'gen_mmd2_clr'}[suite]
                        assert math.isfinite(score[metric]),path
                        valid=True
                record[suite]=valid;counts[r['arm'],c,suite]+=int(valid)
            coverage.append(record)
    out=ROOT/'outputs/_audit/root_probability_20261107';out.mkdir(exist_ok=True)
    with (out/'coverage.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(coverage[0]));w.writeheader();w.writerows(coverage)
    print(f'Trained: {trained}/6060; 404 settings x 3 policies x 5 seeds')
    for arm in ARMS:
        for c in CUTOFFS:print(arm,f'c={c:g}',*[f'{s}={counts[arm,c,s]}/2020' for s in ['paper','cov','mmd']])
    if a.require_complete:
        assert trained==6060 and all(counts[arm,c,s]==2020 for arm in ARMS for c in CUTOFFS for s in ['paper','cov','mmd'])
        print('COMPLETE: 36,360 scoring conditions, including the unmodified references.')


if __name__=='__main__':main()

#!/usr/bin/env python
"""Publish the matched comparison only after all 90 cases are available."""
import csv,logging,sys
from collections import OrderedDict
from pathlib import Path
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
from thesis_completion_data import OUT,STUDIES,metric,atomic_json
import cov_debiased as CD
from compare_gibbs_vae_large import collect,render


def main():
    torch.set_num_threads(4);cache=OrderedDict()
    selected=list(csv.DictReader((OUT/'selected_single_study_runs.tsv').open(),delimiter='\t'))
    cases=[dict(run_dir=r['run_dir'],family='ltn') for r in selected]
    cases += [dict(run_dir=f'outputs/hsingle/s{seed}/{study}/hs_{study}_{family}_mlpdec',family=family)
              for seed in range(5) for study in STUDIES for family in ['dm','dtm']]
    for case in cases:
        run=ROOT/case['run_dir']
        if not (run/'best_model.pt').exists():continue
        for mode in ['prior','posterior']:
            if metric(run,mode) is not None:continue
            result,rows=CD.score(run,mode,1.,.001,'stochastic',case['family'],cache,logging.getLogger('three_studies'))
            path=run/f'metrics_covd_{mode}.json'
            atomic_json(path,result);pd.DataFrame(rows).to_csv(path.with_suffix('.csv'),index=False)
    frame=collect()
    if len(frame)!=90:raise SystemExit(f'{len(frame)}/90 cases complete; existing thesis table retained')
    render(frame)
    from publish_beta_schedule_sweep import build
    build()
    print('Published complete five-seed DM/DTM/LTN comparison and compiled the thesis')


if __name__=='__main__':main()

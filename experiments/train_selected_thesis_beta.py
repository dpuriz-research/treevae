#!/usr/bin/env python
"""Fit only the validation-selected LTN schedule on the three target studies."""
import argparse,csv,logging,subprocess,sys
from collections import OrderedDict
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'experiments'))
from thesis_completion_data import OUT,atomic_json,metric


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--task',type=int,required=True);a=parser.parse_args()
    rows=list(csv.DictReader((OUT/'selected_single_study_runs.tsv').open(),delimiter='\t'))
    row=rows[a.task];run=ROOT/row['run_dir']
    if not (run/'best_model.pt').exists():
        subprocess.run([sys.executable,'experiments/train_treevae.py','--config',row['config']],cwd=str(ROOT),check=True)
    import torch,pandas as pd,cov_debiased as CD
    torch.set_num_threads(1);cache=OrderedDict()
    for mode in ['prior','posterior']:
        if metric(run,mode) is not None:continue
        score,detail=CD.score(run,mode,1.,.001,'stochastic','ltn',cache,logging.getLogger('selected_beta'))
        dest=run/f'metrics_covd_{mode}.json';atomic_json(dest,score);pd.DataFrame(detail).to_csv(dest.with_suffix('.csv'),index=False)
    print('Complete',row,flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python
"""Score retained higher-beta controls with the prose's normalized F."""
from pathlib import Path
from collections import OrderedDict
import json,logging,sys,time
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
import evaluate_cov_frobenius as C
from evaluate_paper_metrics import energy_distance,bray_curtis

def main():
 torch.set_num_threads(4);out=ROOT/'outputs/thesis_beta_20261110';out.mkdir(exist_ok=True)
 args=__import__('argparse').Namespace(tail_temp=1.,tail_cutoff=.001,min_batch_n=15,require_holdout=True)
 rec=[]
 arms=['base','beta10_ladder','beta100_ladder','beta1000_ladder','anneal1000']
 for seed in range(5):
  cache=OrderedDict();sha=None
  for arm in arms:
   run=ROOT/(f'outputs/pseudocount/s{seed}/healthy_ltn_pc0' if arm=='base' else f'outputs/beta/s{seed}/healthy_ltn_'+arm)
   m,b,batches,_,cfg,test=C.load_run(run,cache,args,logging.getLogger('beta'))
   split=json.loads((run/'holdout_split.json').read_text())['test_ids_sha1']
   if sha is None:sha=split
   assert sha==split and len(batches)==36
   rows=[]
   for bid,real,gen in C.prior_draws(m,b,batches,500,test):
    terms=C.cov_terms(real,gen,True)
    rows.append(dict(batch=bid,bc=energy_distance(real,gen,bray_curtis,500,np.random.default_rng(7000)),**terms))
   d=pd.DataFrame(rows);h=pd.read_csv(run/'training_history.csv')
   row=dict(seed=seed,arm=arm,run_dir=str(run.relative_to(ROOT)),bc=d.bc.mean(),F=d.offdiag.sum()/d.real_offdiag_norm.sum(),F_ref=d.offdiag_floor.sum()/d.real_offdiag_norm.sum(),fit_seconds=h.dt.sum(),epochs=len(h),posterior_bc=json.loads((run/'metrics_covd_posterior.json').read_text())['bc_paired'])
   if seed==0:
    with torch.inference_mode():m.generate(batch_id=0,n=500,mode='prior',return_counts=True)
    times=[]
    for trial in range(3):
     torch.manual_seed(8000+trial);start=time.perf_counter()
     with torch.inference_mode():m.generate(batch_id=0,n=500,mode='prior',return_counts=True)
     times.append(time.perf_counter()-start)
    row['generation_500_seconds']=float(np.median(times))
   rec.append(row);pd.DataFrame(rows).to_csv(out/f'{arm}_s{seed}_per_study.csv',index=False)
   print(json.dumps(row),flush=True)
 pd.DataFrame(rec).to_csv(out/'per_seed.csv',index=False)
if __name__=='__main__':main()

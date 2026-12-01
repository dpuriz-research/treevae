#!/usr/bin/env python
"""Matched single-study predictive comparison and CPU generation benchmark.

F is the thesis plug-in Frobenius error on proportions divided by the real
held-out off-diagonal norm (not the separate debiased CLR diagnostic).
DM/DTM parameter chains use Metropolis; only LTN uses PG block Gibbs.
"""
import argparse, json, logging, platform, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve_triangular

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
import evaluate_cov_frobenius as C
from evaluate_paper_metrics import energy_distance, bray_curtis
from treevae import dtm_bayes as D, ltn_gibbs as G
from run_ltn_gibbs_single import rhat

STUDIES=['HMP_2012','QinJ_2012','MehtaRS_2018','SchirmerM_2016','ZeeviD_2015','LifeLinesDeep_2016']

def ltn_generate(draws,n,depth,left,parent,rng):
 """Draw N(mu, precision^-1) using its precision Cholesky, without SVD."""
 index=rng.integers(0,len(draws['mu']),n);p=draws['mu'].shape[1]
 psi=np.empty((n,p))
 for j in np.unique(index):
  rows=np.flatnonzero(index==j)
  L=np.linalg.cholesky(draws['Omega'][j])
  z=rng.normal(size=(p,len(rows)))
  psi[rows]=draws['mu'][j]+solve_triangular(L,z,lower=True,trans='T',check_finite=False).T
 props=G.psi_to_props(psi,left,parent)
 return np.stack([rng.multinomial(depth,q) for q in props])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',default='outputs/single_study_methods_20261110');a=ap.parse_args()
 out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4)
 args=argparse.Namespace(tail_temp=1.,tail_cutoff=.001,min_batch_n=15,require_holdout=True)
 records=[]
 for study in STUDIES:
  cache=OrderedDict();reference=None
  for fam in ['dm','dtm','ltn']:
   run=ROOT/f'outputs/hsingle/s0/{study}/hs_{study}_{fam}_mlpdec'
   m,b,batches,_,cfg,test=C.load_run(run,cache,args,logging.getLogger('comparison'))
   counts=b['dataset'].counts.numpy().astype(float);P=counts/counts.sum(1,keepdims=True)
   real=P[test];depth=int(counts[0].sum());left=b['left_mask'].numpy();parent=b['parent_mask'].numpy()
   ids=tuple(map(str,b['metadata'].index[test]))
   if reference is None:reference=ids
   assert ids==reference,'VAE families do not share test rows'
   assert len(batches)==1 and counts.shape[1]==137 and depth==100000
   hist=pd.read_csv(run/'training_history.csv')
   def vae_draw(seed):
    torch.manual_seed(seed)
    with torch.inference_mode():return m.generate(batch_id=0,n=500,mode='prior',return_counts=True)[1].numpy()
   def add(method,draw,fit,diagnostic=None,source=None):
    gc=draw(7000);gen=gc/gc.sum(1,keepdims=True)
    terms=C.cov_terms(real,gen,True)
    # Warm-up is excluded; timed calls include probability and count sampling.
    draw(7100);times=[]
    for seed in [7200,7201,7202]:
     start=time.perf_counter();draw(seed);times.append(time.perf_counter()-start)
    rec=dict(study=study,family=fam,method=method,seed=0,n_train=int((~test).sum()),n_test=int(test.sum()),K=137,
      bc=energy_distance(real,gen,bray_curtis,500,np.random.default_rng(7000)),F=terms['offdiag_rel'],F_raw=terms['offdiag'],F_denominator=terms['real_offdiag_norm'],F_reference=terms['offdiag_floor_rel'],
      fit_seconds=fit,generation_seconds_500_median=float(np.median(times)),generation_seconds_500_trials=times,
      max_rhat=diagnostic,source=str(source or run),test_ids_sha1=__import__('hashlib').sha1('\n'.join(sorted(ids)).encode()).hexdigest())
    records.append(rec);print(json.dumps(rec),flush=True)
   add('VAE (single study)',vae_draw,float(hist.dt.sum()))
   bayesroot='outputs/ltn_gibbs_single' if fam=='ltn' else f'outputs/{fam}_bayes_single'
   path=ROOT/bayesroot/'s0'/study
   original=json.loads((path/'scores.json').read_text())
   assert original['n_train']==int((~test).sum()) and original['n_test']==int(test.sum())
   if fam=='ltn':
    chains=[np.load(p) for p in sorted(path.glob('chain*.npz'))]
    assert len(chains)==2
    draws={k:np.concatenate([c[k] for c in chains]).astype(float) for k in ['mu','Omega']}
    fit=sum(float(c['seconds']) for c in chains)
    diagnostic=max(original['rhat_mu_max'],original['rhat_sigma_diag_max'])
    generate=lambda seed:ltn_generate(draws,500,depth,left,parent,np.random.default_rng(seed))
    label='PG block Gibbs'
   else:
    chains=np.load(path/'draws.npz')['chains'].astype(float)
    draws=chains.reshape(-1,*chains.shape[2:])
    fit=original['seconds_mle']+original['seconds_bayes']
    diagnostic=max(v for k,v in original.items() if k.startswith('rhat_') and k.endswith('_max'))
    if fam=='dtm':generate=lambda seed:D.generate(draws,500,depth,left,parent,np.random.default_rng(seed))
    else:generate=lambda seed:D.dm_generate(draws,500,depth,np.random.default_rng(seed))
    label='Bayesian Metropolis'
   add(label,generate,fit,diagnostic,path)
 frame=pd.DataFrame(records);frame.to_csv(out/'per_study.csv',index=False)
 summary=[]
 for fam in ['dm','dtm','ltn']:
  va=frame[(frame.family==fam)&(frame.method=='VAE (single study)')].set_index('study')
  ba=frame[(frame.family==fam)&(frame.method!='VAE (single study)')].set_index('study')
  row=dict(family=fam,n_studies=len(va))
  for metric in ['bc','F']:
   row.update({metric+'_vae_mean':float(va[metric].mean()),metric+'_bayes_mean':float(ba[metric].mean()),metric+'_vae_better_studies':int((va[metric]<ba[metric]).sum()),metric+'_ratio_of_means':float(va[metric].mean()/ba[metric].mean())})
  summary.append(row)
 pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
 cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),'unknown')
 (out/'provenance.json').write_text(json.dumps(dict(node=platform.node(),cpu=cpu,threads=torch.get_num_threads(),generation_draws=500,generation_trials=3,warmup_calls=1,training_timing='VAE: sum of train+validation epoch dt; Bayesian: MLE plus both parameter chains, or sum of LTN chain durations; loading and scoring excluded',F_definition='offdiag Frobenius proportions / real offdiag Frobenius',sampler_caveat='DM/DTM use Metropolis; LTN uses PG block Gibbs. Model flexibility also differs, so these are not inference-only ablations.',records=records),indent=2)+'\n')
 print(pd.DataFrame(summary).to_string(index=False),flush=True)
if __name__=='__main__':main()

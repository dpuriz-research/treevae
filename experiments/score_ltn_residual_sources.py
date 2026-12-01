#!/usr/bin/env python
"""Training-derived interventions separating LTN residual location, scale, and shape."""
import argparse,csv,json,logging,os
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
import evaluate_cov_frobenius as cov
import evaluate_mmd as mmd
from evaluate_paper_metrics import energy_distance
from treevae.tree import sample_counts

ROOT=Path(__file__).resolve().parent.parent
ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);a=ap.parse_args();torch.set_num_threads(1)
plan=[r for r in csv.DictReader((ROOT/'experiments/dependence_mechanism_runs.tsv').open(),delimiter='\t') if r['family']=='ltn' and r['study']=='on'];row=plan[a.index]
smoke=os.environ.get('RESIDUAL_SMOKE')=='1'
out=ROOT/('outputs/_smoke_ltn_residual_sources' if smoke else 'outputs/ltn_residual_sources')/f's{row["seed"]}'/row['decoder'];out.mkdir(parents=True,exist_ok=True)
if (out/'summary.json').exists():print('Already scored',out);raise SystemExit(0)
run=ROOT/row['run_dir'];a.tail_temp,a.tail_cutoff,a.min_batch_n,a.require_holdout=1.,.001,15,True
model,bundle,batches,kind,cfg,test=cov.load_run(run,OrderedDict(),a,logging.getLogger('residual_sources'))
assert kind=='tree' and bundle['K']==137 and len(batches)==36 and cfg['psi_cov']=='glasso'
counts=bundle['dataset'].counts;st=bundle['dataset'].b_n;s=st.numpy();P=cov._props(counts);train=np.flatnonzero(~test)
res=model.psi_residual;prior_cov=torch.linalg.inv(res.precision()).detach().numpy().astype(float)
gamma=mmd.bandwidths(bundle,batches,test)
with torch.no_grad():
    means=[];variances=[]
    for ids in np.array_split(train,max(1,int(np.ceil(len(train)/256)))):
        h=model._enc_hidden(counts[ids],st[ids]);mu,lv=res.posterior(h);means.append(mu.numpy());variances.append(lv.exp().numpy())
    means=np.concatenate(means);variances=np.concatenate(variances)

def moments(ix):
    X=means[ix].astype(float);S=np.cov(X,rowvar=False)+np.diag(variances[ix].mean(0));S=(S+S.T)/2
    chol=np.linalg.cholesky(S+np.eye(len(S))*1e-8)
    return X.mean(0),S,chol

global_mean,global_cov,global_chol=moments(np.arange(len(train)))
prior_chol=np.linalg.cholesky(prior_cov)
rows=[];stats=[]
modes=['prior','pooled_q_eps','study_q_eps','pooled_gaussian','study_mean','study_covariance','study_gaussian','study_gaussian_diagonal']
use_batches=[int(np.argmax(np.bincount(s[train])))] if smoke else batches
for b in use_batches:
    local=np.flatnonzero(s[train]==b);bm,bc,bl=moments(local)
    stats.append(dict(batch=int(b),n_train=len(local),mean_norm=float(np.linalg.norm(bm)),
        trace_ratio=float(np.trace(bc)/np.trace(prior_cov)),cov_relative=float(np.linalg.norm(bc-prior_cov)/np.linalg.norm(bc)),
        mean_standardized_rms=float(np.sqrt(np.mean(bm**2/np.diag(prior_cov))))))
    real=P[(s==b)&test];n=max(len(real),500)
    for mode in modes:
        torch.manual_seed(9000+int(b));rng=np.random.default_rng(9000+int(b))
        with torch.no_grad():u=model.sample_u_prior(n,'cpu');sb=torch.full((n,),int(b),dtype=torch.long);z=model._apply_uz(u,sb,sample=True)
        W=rng.standard_normal((n,model.n_nodes))
        if mode=='prior':eps=W@prior_chol.T
        elif mode=='pooled_gaussian':eps=global_mean+W@global_chol.T
        elif mode=='study_mean':eps=bm+W@prior_chol.T
        elif mode=='study_covariance':eps=W@bl.T
        elif mode=='study_gaussian':eps=bm+W@bl.T
        elif mode=='study_gaussian_diagonal':eps=bm+W*np.sqrt(np.diag(bc))
        else:
            choices=rng.choice(local if mode=='study_q_eps' else np.arange(len(train)),n,replace=True)
            eps=means[choices]+W*np.sqrt(variances[choices])
        with torch.no_grad():
            p=model._tail(model._gated_props(z,sb,True,eps=torch.as_tensor(eps,dtype=torch.float32)))
            generated=cov._props(sample_counts(p,depth=100000))
        c=cov.cov_terms(real,generated,floor=True);mm=mmd.batch_terms(real,generated,gamma,300,np.random.default_rng(int(b)))
        mse=float(((real>0).sum(1).mean()-(generated>0).sum(1).mean())**2)
        rows.append(dict(batch=int(b),mode=mode,n_real=len(real),mmd_clr=mm['mmd2_clr'],F=c['offdiag'],F_relative=c['offdiag_rel'],
            bc=energy_distance(real,generated,lambda A,B:cdist(A,B,'cityblock')/2,300,np.random.default_rng(int(b))),
            richness_mse=mse,real_richness=float((real>0).sum(1).mean()),gen_richness=float((generated>0).sum(1).mean())))
pd.DataFrame(rows).to_csv(out/'per_batch.csv',index=False);pd.DataFrame(stats).to_csv(out/'study_moments.csv',index=False)
meta=dict(seed=int(row['seed']),decoder=row['decoder'],n_batches=len(use_batches),train_rows_only=True,posthoc_diagnostic=True,
    learned_prior_covariance='shared across studies',sources=modes,gen_floor=500,metric_cap=300,
    global_prior_posterior_cov_relative=float(np.linalg.norm(prior_cov-global_cov)/np.linalg.norm(global_cov)))
temp=out/'summary.tmp';temp.write_text(json.dumps(meta,indent=2)+'\n');temp.replace(out/'summary.json')
print('LTN RESIDUAL SOURCES COMPLETE',out,flush=True)

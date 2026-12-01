#!/usr/bin/env python
"""Plain fixed-parameter DM/DTM references, without any latent mixture or NN.

Fit the observed training counts by float64 likelihood optimization. Separate
study fits and one pooled fit are both evaluated on held-out rows; these are
estimator references, not capacity-matched VAE ablations.
"""
import argparse,csv,json,logging,os
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize,check_grad
from scipy.special import gammaln,digamma,expit,logit
from scipy.spatial.distance import cdist
import evaluate_cov_frobenius as cov
import evaluate_mmd as mmd
from evaluate_paper_metrics import energy_distance
from treevae.tree import tree_ratio_to_proportions,sample_counts

ROOT=Path(__file__).resolve().parent.parent
ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args()
torch.set_num_threads(1);smoke=os.environ.get('CLASSICAL_SMOKE')=='1'
out=ROOT/('outputs/_smoke_classical_references' if smoke else 'outputs/classical_references')/f's{a.seed}';out.mkdir(parents=True,exist_ok=True)
if (out/'summary.json').exists():print('Already scored',out);raise SystemExit(0)
row=next(r for r in csv.DictReader((ROOT/'experiments/full_healthy_factorial_runs.tsv').open(),delimiter='\t') if r['family']=='dm' and r['study']=='on' and r['decoder']=='neural' and int(r['seed'])==a.seed)
a.tail_temp,a.tail_cutoff,a.min_batch_n,a.require_holdout=1.,.001,15,True
_,bundle,batches,_,cfg,test=cov.load_run(ROOT/row['run_dir'],OrderedDict(),a,logging.getLogger('classical'))
assert bundle['K']==137 and len(bundle['dataset'])==7433 and cfg['count_depth']==100000
counts=bundle['dataset'].counts;C=counts.numpy().astype(float);s=bundle['dataset'].b_n.numpy();P=C/C.sum(1,keepdims=True)
gamma=mmd.bandwidths(bundle,batches,test);fits=[];rows=[];parameters={}

def dm_loss_gradient(t,X):
    alpha=np.exp(t);total=alpha.sum();N=X.sum(1)
    value=gammaln(total)-gammaln(total+N)+(gammaln(X+alpha)-gammaln(alpha)).sum(1)
    grad=(digamma(total)-digamma(total+N))[:,None]+digamma(X+alpha)-digamma(alpha)
    return -float(value.mean()),-grad.mean(0)*alpha

def fit_dm(X):
    p=X/X.sum(1,keepdims=True);mean=np.maximum(p.mean(0),1e-10);mean/=mean.sum()
    var=p.var(0);valid=(mean>1e-6)&(var>1e-12)
    trial=mean[valid]*(1-mean[valid])/var[valid]-1
    concentration=np.clip(np.median(trial[trial>0]) if np.any(trial>0) else 10,.01,10000)
    candidates=[]
    for scale in [concentration,1.,100.]:
        init=np.log(np.maximum(mean*scale,np.exp(-18)))
        opt=minimize(dm_loss_gradient,init,args=(X,),jac=True,method='L-BFGS-B',bounds=[(-18,18)]*len(mean),options={'maxiter':600,'ftol':1e-12,'gtol':1e-7,'maxls':40})
        candidates.append(opt)
    opt=min(candidates,key=lambda x:x.fun)
    return np.exp(opt.x),dict(success=bool(opt.success),loss=float(opt.fun),iterations=int(opt.nit),gradient_max=float(np.abs(opt.jac).max()),message=str(opt.message))

def beta_loss_gradient(t,L,R):
    alpha,beta=np.exp(t);total=alpha+beta;N=L+R
    value=gammaln(L+alpha)+gammaln(R+beta)-gammaln(N+total)-gammaln(alpha)-gammaln(beta)+gammaln(total)
    common=digamma(total)-digamma(N+total)
    gradient=np.array([(digamma(L+alpha)-digamma(alpha)+common).mean()*alpha,(digamma(R+beta)-digamma(beta)+common).mean()*beta])
    return -float(value.mean()),-gradient

def fit_dtm(X):
    L=X@bundle['left_mask'].numpy().T;N=X@bundle['parent_mask'].numpy().T;R=N-L
    alpha=[];beta=[];details=[]
    for j in range(L.shape[1]):
        live=N[:,j]>0
        if not live.any():alpha.append(.5);beta.append(.5);continue
        l=L[live,j];r=R[live,j];mean=np.clip((l.sum()+.5)/(l.sum()+r.sum()+1),1e-8,1-1e-8)
        candidates=[]
        for concentration in [1.,10.]:
            initial=np.log([max(mean*concentration,np.exp(-18)),max((1-mean)*concentration,np.exp(-18))])
            opt=minimize(beta_loss_gradient,initial,args=(l,r),jac=True,method='L-BFGS-B',bounds=[(-18,18)]*2,options={'maxiter':300,'ftol':1e-12,'gtol':1e-7,'maxls':40})
            candidates.append(opt)
        opt=min(candidates,key=lambda x:x.fun);aa,bb=np.exp(opt.x);alpha.append(aa);beta.append(bb)
        details.append(dict(success=bool(opt.success),loss=float(opt.fun),iterations=int(opt.nit),gradient_max=float(np.abs(opt.jac).max())))
    return np.asarray(alpha),np.asarray(beta),dict(nodes_fitted=len(details),nodes_success=sum(d['success'] for d in details),loss_sum=sum(d['loss'] for d in details),max_iterations=max(d['iterations'] for d in details))

def measure(real,gen,b):
    c=cov.cov_terms(real,gen,floor=True);mm=mmd.batch_terms(real,gen,gamma,300,np.random.default_rng(b))
    R=np.cov(real,rowvar=False);G=np.cov(gen,rowvar=False);np.fill_diagonal(R,0);np.fill_diagonal(G,0)
    nr,ng=np.linalg.norm(R),np.linalg.norm(G)
    mse=float(((real>0).sum(1).mean()-(gen>0).sum(1).mean())**2)
    return dict(bc=energy_distance(real,gen,lambda A,B:cdist(A,B,'cityblock')/2,300,np.random.default_rng(b)),mmd_clr=mm['mmd2_clr'],
        F=c['offdiag'],F_relative=c['offdiag']/nr,offnorm_ratio=ng/nr,alignment=float((R*G).sum()/max(nr*ng,1e-15)),
        richness_mse=mse,real_richness=float((real>0).sum(1).mean()),gen_richness=float((gen>0).sum(1).mean()))

if smoke:
    # Check actual analytic gradients against finite differences before fitting.
    X=C[~test][:30];t=np.log(np.ones(C.shape[1])*.1)
    rng=np.random.default_rng(2);direction=rng.normal(size=len(t));direction/=np.linalg.norm(direction);h=1e-3
    val,grad=dm_loss_gradient(t,X)
    finite=(dm_loss_gradient(t+h*direction,X)[0]-dm_loss_gradient(t-h*direction,X)[0])/(2*h)
    assert np.isclose(finite,grad@direction,atol=2e-5,rtol=2e-4),(finite,grad@direction)
    l=X[:,0];r=X.sum(1)-l;t=np.log([.3,3.])
    error=check_grad(lambda v:beta_loss_gradient(v,l,r)[0],lambda v:beta_loss_gradient(v,l,r)[1],t,epsilon=1e-3)
    assert error<.02,error

use_batches=[int(np.argmax(np.bincount(s[~test])))] if smoke else batches
for scope in ['pooled','study']:
    populations=[-1] if scope=='pooled' else use_batches
    for population in populations:
        select=~test if population==-1 else (s==population)&~test;X=C[select]
        alpha,diag=fit_dm(X);parameters[f'dm_{scope}_{population}']=alpha
        fits.append(dict(family='dm',scope=scope,population=int(population),**diag))
        aa,bb,diag=fit_dtm(X);parameters[f'dtm_a_{scope}_{population}']=aa;parameters[f'dtm_b_{scope}_{population}']=bb
        fits.append(dict(family='dtm',scope=scope,population=int(population),**diag))
    for b in use_batches:
        pop=-1 if scope=='pooled' else b;real=P[(s==b)&test];n=max(len(real),500)
        rng=np.random.default_rng(5000+b)
        alpha=parameters[f'dm_{scope}_{pop}'];gen=rng.dirichlet(np.maximum(alpha,1e-12),size=n)
        torch.manual_seed(7000+b);draw=sample_counts(torch.as_tensor(gen,dtype=torch.float32),depth=100000);gen=cov._props(draw)
        rows.append(dict(family='dm',study='on' if scope=='study' else 'off',batch=int(b),n_real=len(real),**measure(real,gen,b)))
        theta=rng.beta(parameters[f'dtm_a_{scope}_{pop}'],parameters[f'dtm_b_{scope}_{pop}'],size=(n,bundle['n_nodes']))
        psi=torch.as_tensor(logit(np.clip(theta,1e-6,1-1e-6)),dtype=torch.float32)
        gen=tree_ratio_to_proportions(psi,bundle['left_mask'],bundle['parent_mask'])
        torch.manual_seed(7000+b);gen=cov._props(sample_counts(gen,depth=100000))
        rows.append(dict(family='dtm',study='on' if scope=='study' else 'off',batch=int(b),n_real=len(real),**measure(real,gen,b)))
pd.DataFrame(rows).to_csv(out/'per_batch.csv',index=False);pd.DataFrame(fits).to_csv(out/'fit_diagnostics.csv',index=False)
np.savez_compressed(out/'fixed_parameters.npz',**parameters)
meta=dict(seed=a.seed,n_batches=len(use_batches),samples=7433,taxa=137,latent_variable=False,neural_parameters=0,
    estimation='float64 multi-start L-BFGS-B; fixed DM/DTM parameters per population',
    target_depth=100000,gen_floor=500,metric_cap=300,holdout='same 70/30 within-study split as full healthy factorial',
    comparison='separate-study fits versus pooled fit; estimator reference, not capacity-matched ablation')
temp=out/'summary.tmp';temp.write_text(json.dumps(meta,indent=2)+'\n');temp.replace(out/'summary.json')
print('CLASSICAL REFERENCES COMPLETE',out,flush=True)

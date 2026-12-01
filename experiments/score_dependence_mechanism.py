#!/usr/bin/env python
"""Post hoc dependence diagnostics on existing held-out full-healthy fits.

Training-aggregate posterior swaps diagnose the prior/predictive gap. CLR
mean alignment and rank-normalized kernel discrepancies are test-informed
feature diagnostics, not improved generative models or official scores.
"""
import argparse,csv,hashlib,json,logging,os
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.special import ndtri
import evaluate_cov_frobenius as cov
import evaluate_mmd as mmd
from treevae.tree import sample_counts
from treevae.eval_metrics import clr,_median_gamma,_sq_dists
from evaluate_paper_metrics import energy_distance

ROOT=Path(__file__).resolve().parent.parent
ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);a=ap.parse_args()
torch.set_num_threads(1)
plan=list(csv.DictReader((ROOT/'experiments/dependence_mechanism_runs.tsv').open(),delimiter='\t'));row=plan[a.index]
smoke=os.environ.get('DEPENDENCE_SMOKE')=='1'
out=ROOT/('outputs/_smoke_dependence_mechanism' if smoke else 'outputs/dependence_mechanism')/f's{row["seed"]}'/f'{row["family"]}_study{row["study"]}_{row["decoder"]}'
out.mkdir(parents=True,exist_ok=True)
if (out/'summary_v2.json').exists():print('Already scored',out);raise SystemExit(0)
run=ROOT/row['run_dir'];a.tail_temp,a.tail_cutoff,a.min_batch_n,a.require_holdout=1.,.001,15,True
model,bundle,batches,kind,cfg,test=cov.load_run(run,OrderedDict(),a,logging.getLogger('dependence'))
assert bundle['K']==137 and len(bundle['dataset'])==7433 and len(batches)==36
assert cfg['count_depth']==100000 and cfg['u_prior']=='learned_gaussian' and not cfg['zero_inflated']
assert cfg['train_seed']==int(row['seed'])
counts=bundle['dataset'].counts;st=bundle['dataset'].b_n;s=st.numpy();props=cov._props(counts)
train=np.flatnonzero(~test);train_sizes=np.bincount(s[train]);large=set(np.argsort(train_sizes)[-8:].tolist())
gamma=mmd.bandwidths(bundle,batches,test)
res=getattr(model,'psi_residual',None) if row['family']=='ltn' else None
if row['family']=='ltn':assert res is not None and cfg.get('psi_dist','legacy')=='legacy'
eps_diag=torch.linalg.inv(res.precision()).diagonal().sqrt().detach() if res is not None else None

def covariance_geometry(X,Y):
    R=cov._centred_cov(np.asarray(X,dtype=float))[0];G=cov._centred_cov(np.asarray(Y,dtype=float))[0]
    ro=R.copy();go=G.copy();np.fill_diagonal(ro,0);np.fill_diagonal(go,0)
    nr,ng=np.linalg.norm(ro),np.linalg.norm(go);dot=float((ro*go).sum())
    return dict(F=float(np.linalg.norm(ro-go)),real_offnorm=float(nr),gen_offnorm=float(ng),
        F_relative=float(np.linalg.norm(ro-go)/max(nr,1e-15)),offnorm_ratio=float(ng/max(nr,1e-15)),
        alignment=float(dot/max(nr*ng,1e-15)),variance_ratio=float(np.trace(G)/max(np.trace(R),1e-15)))

def rank_features(X,seed):
    # Independent random tie-breaking per coordinate; exact equal empirical marginals.
    rng=np.random.default_rng(seed);order=np.lexsort((rng.random(X.shape),X),axis=0)
    ranks=np.empty_like(X,dtype=float)
    np.put_along_axis(ranks,order,np.broadcast_to(np.arange(len(X))[:,None],X.shape),axis=0)
    return ndtri((ranks+.5)/len(X))

def rank_discrepancy(X,Y,b):
    n=min(len(X),len(Y),200);rng=np.random.default_rng(8000+b)
    ix=rng.choice(len(X),n,replace=False);iy=rng.choice(len(Y),n,replace=False);values=[]
    for rep in range(3):
        A=rank_features(X[ix],10000+b*10+rep);B=rank_features(Y[iy],20000+b*10+rep)
        g=float(_median_gamma(A))
        # V-statistic: descriptive discrepancy after estimated rank transforms.
        values.append(float(np.exp(-g*_sq_dists(A,A)).mean()+np.exp(-g*_sq_dists(B,B)).mean()-2*np.exp(-g*_sq_dists(A,B)).mean()))
    return float(np.mean(values))

def measure(real,gen,b):
    rng=np.random.default_rng(b);n=min(len(real),300);m=min(len(gen),300)
    X=clr(real[rng.choice(len(real),n,replace=False)],eps=1e-6).astype(float)
    Y=clr(gen[rng.choice(len(gen),m,replace=False)],eps=1e-6).astype(float)
    mm=mmd.mmd2_unbiased(X,Y,gamma['clr'])
    kxx=np.exp(-gamma['clr']*_sq_dists(X,X)).mean();kyy=np.exp(-gamma['clr']*_sq_dists(Y,Y)).mean()
    # Feature matching uses test means: report a descriptive nonnegative V-statistic.
    raw_v=float(kxx+kyy-2*np.exp(-gamma['clr']*_sq_dists(X,Y)).mean())
    centred=float(kxx+kyy-2*np.exp(-gamma['clr']*_sq_dists(X,Y-Y.mean(0)+X.mean(0))).mean())
    assert raw_v>=-1e-10 and centred>=-1e-10
    sq=float(((real>0).sum(1).mean()-(gen>0).sum(1).mean())**2)
    result=dict(bc=energy_distance(real,gen,lambda A,B:cdist(A,B,'cityblock')/2,300,np.random.default_rng(b)),
        mmd_clr=mm,mmd_clr_v=raw_v,mmd_clr_mean_matched=centred,rank_discrepancy=rank_discrepancy(X,Y,b),
        clr_mean_gap=float(np.linalg.norm(X.mean(0)-Y.mean(0))),richness_mse=sq,
        real_richness=float((real>0).sum(1).mean()),gen_richness=float((gen>0).sum(1).mean()),
        taxon_mean_rmse=float(np.sqrt(((real.mean(0)-gen.mean(0))**2).mean())))
    result.update(covariance_geometry(real,gen))
    result.update({'clr_'+k:v for k,v in covariance_geometry(X,Y).items()})
    return result

@torch.no_grad()
def posterior_cache():
    mus=[];lvs=[];emus=[];elvs=[]
    for ids in np.array_split(train,max(1,int(np.ceil(len(train)/256)))):
        h=model._enc_hidden(counts[ids],st[ids]);mu,lv,fac=model._posterior(h)
        assert fac is None,'Full-covariance encoder needs explicit aggregate moment handling'
        mus.append(mu);lvs.append(lv)
        if res is not None:
            em,el=res.posterior(h);emus.append(em);elvs.append(el)
    return torch.cat(mus),torch.cat(lvs),(torch.cat(emus) if emus else None),(torch.cat(elvs) if elvs else None)

mu,lv,em,el=posterior_cache()
local_index={int(original):i for i,original in enumerate(train)}
@torch.no_grad()
def draw(b,mode,n):
    torch.manual_seed(3000+b);rng=np.random.default_rng(4000+b)
    candidates=train[s[train]==b];ids=np.array([local_index[int(i)] for i in rng.choice(candidates,n,replace=True)])
    uq=mu[ids]+torch.exp(lv[ids]/2)*torch.randn_like(mu[ids])
    eq=(em[ids]+torch.exp(el[ids]/2)*torch.randn_like(em[ids])) if res is not None else None
    # Identical posterior proposals and prior draws are reused across source swaps.
    up=model.sample_u_prior(n,'cpu');u=uq if mode in ('train_q_u','train_q_joint') else up
    eps=eq if mode in ('train_q_eps','train_q_joint') else None
    sb=torch.full((n,),int(b),dtype=torch.long);z=model._apply_uz(u,sb,sample=True)
    if mode=='diag_eps':eps=torch.randn(n,len(eps_diag))*eps_diag
    p=model._gated_props(z,sb,True,eps=eps) if res is not None else model._gated_props(z,sb,True)
    p=model._tail(p)
    c=sample_counts(p,depth=100000)
    return cov._props(c)

@torch.no_grad()
def components(b,real):
    torch.manual_seed(6000+b);outer,inner=(32,8) if smoke else (128,32)
    u=model.sample_u_prior(outer,'cpu');sb=torch.full((outer,),b,dtype=torch.long)
    z=model._apply_uz(u,sb,sample=True).repeat_interleave(inner,0);ss=sb.repeat_interleave(inner)
    p=model._tail(model._gated_props(z,ss,True)).numpy().reshape(outer,inner,-1)
    centred=p-p.mean(1,keepdims=True)
    W=np.einsum('ork,orl->kl',centred,centred)/(outer*(inner-1))
    B=np.cov(p.mean(1),rowvar=False)-W/inner
    R=np.cov(real,rowvar=False);np.fill_diagonal(R,0);nr=np.linalg.norm(R)
    out={}
    for key,C in [('within',W),('between',B)]:
        C=C.copy();np.fill_diagonal(C,0);nn=np.linalg.norm(C)
        out[key+'_offnorm_ratio']=float(nn/max(nr,1e-15))
        out[key+'_alignment']=float((C*R).sum()/max(nn*nr,1e-15))
    out['outer'],out['inner']=outer,inner
    return out

rows=[];comp=[]
modes=['prior','train_q_u']+(['train_q_eps','train_q_joint','diag_eps'] if res is not None else [])
use_batches=[int(np.argmax(train_sizes)),int(np.argmin(train_sizes))] if smoke else batches
for b in use_batches:
    real=props[(s==b)&test];n=max(len(real),500)
    for mode in modes:
        generated=draw(int(b),mode,n);assert np.isfinite(generated).all()
        rows.append(dict(batch=int(b),large_study=b in large,mode=mode,n_real=len(real),n_gen=n,**measure(real,generated,b)))
    rng=np.random.default_rng(5000+b);tr=props[(s==b)&~test]
    empirical=tr[rng.choice(len(tr),n,replace=True)]
    perm=np.stack([rng.permutation(empirical[:,k]) for k in range(tr.shape[1])],axis=1)
    perm=perm/np.clip(perm.sum(1,keepdims=True),1e-12,None)
    for mode,generated in [('train_rows',empirical),('column_permutation',perm)]:
        rows.append(dict(batch=int(b),large_study=b in large,mode=mode,n_real=len(real),n_gen=n,**measure(real,generated,b)))
    if b in large:comp.append(dict(batch=int(b),**components(int(b),real)))
frame=pd.DataFrame(rows);frame.to_csv(out/'per_batch_v2.csv',index=False)
pd.DataFrame(comp).to_csv(out/'covariance_components_v2.csv',index=False)
hist=pd.read_csv(run/'training_history.csv');best=hist.loc[hist.val_loss.idxmin()]
diagnostics={k:float(best[k]) for k in ['epoch','val_loss','val_recon','val_kl','val_kl_eps']}
if res is not None:
    prior=torch.linalg.inv(res.precision()).detach().numpy().astype(float)
    means=em.numpy().astype(float);aggregate=np.cov(means,rowvar=False)+np.diag(el.exp().mean(0).numpy())
    diagnostics.update(eps_prior_trace=float(np.trace(prior)),eps_aggregate_trace=float(np.trace(aggregate)),
        eps_prior_aggregate_trace_ratio=float(np.trace(prior)/np.trace(aggregate)),
        eps_prior_aggregate_cov_relative=float(np.linalg.norm(prior-aggregate)/np.linalg.norm(aggregate)),
        eps_aggregate_mean_norm=float(np.linalg.norm(means.mean(0))))
meta=dict(**{k:row[k] for k in ['family','study','decoder','seed','run_dir']},n_batches_scored=len(use_batches),
    score_version=2,
    cohort='full 36-study healthy',posthoc_diagnostic=True,official_scores_unchanged=True,
    posterior_sources='training pool only; held-out inputs never encoded',
    gen_floor=500,metric_cap=300,rank_tie_replicates=3,threads=1,diagnostics=diagnostics,
    source_checkpoint_sha256=hashlib.sha256((run/'best_model.pt').read_bytes()).hexdigest())
temp=out/'summary_v2.tmp';temp.write_text(json.dumps(meta,indent=2)+'\n');temp.replace(out/'summary_v2.json')
print('DEPENDENCE DIAGNOSTIC COMPLETE',out,flush=True)

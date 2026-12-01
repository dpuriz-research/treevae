#!/usr/bin/env python
"""Bounded reconstruction of v5 Figures 3 and 10; all differences recorded."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
from treevae import ltn_gibbs as G
from ltn_paper_mixed import LTNMatrixNormalMixed
OUT=ROOT/'outputs/ltn_source_reproduction_20261110'


def load():
    directory=OUT/'diabimmune'
    counts=np.loadtxt(directory/'counts.csv',delimiter=',')
    left=np.loadtxt(directory/'left_mask.csv',delimiter=',');parent=np.loadtxt(directory/'parent_mask.csv',delimiter=',')
    return counts,left,parent


def fit(args):
    import torch
    torch.set_num_threads(4)
    counts,left,parent=load();directory=OUT/'diabimmune'
    X=np.loadtxt(directory/'design.csv',delimiter=',');groups=np.loadtxt(directory/'groups.csv',delimiter=',',dtype=int)
    all_ids=(directory/'samples.txt').read_text().splitlines();ids=(directory/'design_samples.txt').read_text().splitlines()
    rows=np.array([all_ids.index(name) for name in ids]);counts=counts[rows]
    Y,YL=G.node_counts(counts,left,parent)
    start=time.time();model=LTNMatrixNormalMixed(Y,YL,X,groups,seed=71+args.chain)
    draws=model.run(args.iters,args.iters//2,args.thin)
    directory=OUT/'mixed';directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/f'chain{args.chain}.npz',**{k:v.astype(np.float32) for k,v in draws.items()},
                        iters=args.iters,burn=args.iters//2,thin=args.thin,seconds=time.time()-start,rows=rows)


def individual(args):
    import pandas as pd,torch
    torch.set_num_threads(4)
    counts,left,parent=load();meta=pd.read_csv(OUT/'diabimmune/metadata.csv')
    subject=meta.Subject_ID.value_counts().index[0]
    rows=np.flatnonzero(meta.Subject_ID.to_numpy()==subject)
    Y,YL=G.node_counts(counts[rows],left,parent)
    draws=G.LTNGibbs(lam=10.,seed=81+args.chain).run(Y,YL,args.iters,args.iters//2,args.thin,log_every=100)
    directory=OUT/'individual';directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/f'chain{args.chain}.npz',**{k:v.astype(np.float32) for k,v in draws.items()},
                        subject=str(subject),rows=rows,iters=args.iters)


def zero_summary(real,predictions,out,prefix):
    observed=[(real==0).mean(0),(real==0).mean(1)]
    generated=[(predictions==0).mean(1),(predictions==0).mean(2)]
    summary={};points={}
    for label,obs,gen in zip(['per_otu','per_sample'],observed,generated):
        lo,hi=np.quantile(gen,[.025,.975],axis=0);mean=gen.mean(0)
        summary[label]=dict(coverage_95=float(((lo<=obs)&(obs<=hi)).mean()),
                           rmse=float(np.sqrt(np.mean((mean-obs)**2))),
                           observed_mean=float(obs.mean()),predicted_mean=float(mean.mean()))
        points[label]=dict(observed=obs,mean=mean,lo=lo,hi=hi)
    (out/(prefix+'_summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
    return points,summary


def predict(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    counts,left,parent=load();directory=OUT/'mixed'
    chains=[np.load(directory/f'chain{k}.npz') for k in range(2)]
    assert np.array_equal(chains[0]['rows'],chains[1]['rows'])
    counts=counts[chains[0]['rows']];depth=counts.sum(1).astype(int)
    X=np.loadtxt(OUT/'diabimmune/design.csv',delimiter=',');groups=np.loadtxt(OUT/'diabimmune/groups.csv',delimiter=',',dtype=int)
    rng=np.random.default_rng(1015);replicates=[]
    for replicate in range(500):
        c=chains[replicate%2];j=rng.integers(len(c['B']))
        psi=X@c['B'][j]+c['gamma'][j][groups]+rng.normal(size=(len(X),left.shape[0]))/np.sqrt(c['phi'][j])
        proportions=G.psi_to_props(psi,left,parent)
        replicates.append(np.stack([rng.multinomial(d,p) for d,p in zip(depth,proportions)]))
    generated=np.asarray(replicates)
    points,summary=zero_summary(counts,generated,directory,'posterior_predictive_zeros')
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,label,title in zip(axes,['per_otu','per_sample'],['Zeros by OTU','Zeros by sample']):
        p=points[label];ax.vlines(p['observed'],p['lo'],p['hi'],alpha=.3,lw=.6)
        ax.scatter(p['observed'],p['mean'],s=8);ax.plot([0,1],[0,1],color='black',lw=.7)
        ax.set(xlabel='Observed zero fraction',ylabel='Posterior predictive zero fraction',title=title,xlim=(0,1),ylim=(0,1))
    fig.suptitle('Reconstruction of v5 Figure 10; convergence must be checked')
    fig.savefig(directory/'posterior_predictive_zeros.pdf');fig.savefig(directory/'posterior_predictive_zeros.png',dpi=180)
    # Diagnostics are part of the result, never an implicit validation claim.
    diagnostics={}
    for name in ['B','gamma','phi']:
        x=np.stack([c[name].reshape(len(c[name]),-1) for c in chains]).astype(float)
        # Split-chain Rhat; saved per-parameter values allow later diagnostics.
        half=x.shape[1]//2;x=np.concatenate([x[:,:half],x[:,-half:]],axis=0)
        W=x.var(1,ddof=1).mean(0);B=half*x.mean(1).var(0,ddof=1)
        rh=np.sqrt(((half-1)/half*W+B/half)/W)
        diagnostics[name]=dict(max_rhat=float(np.max(rh)),share_above_1_1=float((rh>1.1).mean()))
    (directory/'convergence.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    print(json.dumps(dict(zeros=summary,convergence=diagnostics)),flush=True)


def scales(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    counts,left,parent=load();directory=OUT/'individual'
    chains=[np.load(directory/f'chain{k}.npz') for k in range(2)]
    mu=np.concatenate([c['mu'] for c in chains]).mean(0)
    omega=np.concatenate([c['Omega'] for c in chains]).mean(0).astype(float)
    covariance=np.linalg.inv(omega);depth=int(np.median(counts[chains[0]['rows']].sum(1)))
    rng=np.random.default_rng(1003);fig,axes=plt.subplots(2,3,figsize=(11,6),constrained_layout=True);summary=[]
    for row,settings in enumerate([[(s,1) for s in [1,2,3]],[(1,s) for s in [1,5,10]]]):
        for col,(mean_scale,var_scale) in enumerate(settings):
            psi=rng.multivariate_normal(mu*mean_scale,covariance*var_scale,size=2000)
            props=G.psi_to_props(psi,left,parent)
            generated=np.stack([rng.multinomial(depth,p) for p in props]);zeros=(generated==0)
            values=zeros.mean(0) if row==0 else zeros.mean(1)
            axes[row,col].hist(values,bins=np.linspace(0,1,21));axes[row,col].set(xlim=(0,1),xlabel='Zero fraction by '+('OTU' if row==0 else 'sample'),title=f'mean x{mean_scale}; variance x{var_scale}')
            summary.append(dict(mean_scale=mean_scale,variance_scale=var_scale,zero_fraction=float(zeros.mean()),median_richness=float(np.median((~zeros).sum(1)))))
    fig.suptitle('Qualitative reconstruction of v5 Figure 3; fitted baseline individual differs')
    fig.savefig(directory/'zero_scaling.pdf');fig.savefig(directory/'zero_scaling.png',dpi=180)
    (directory/'zero_scaling.json').write_text(json.dumps(dict(subject=str(chains[0]['subject']),depth=depth,summary=summary,
        status='qualitative reconstruction; paper does not identify the individual or provide fitted baseline parameters'),indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['fit','individual','predict','scales'])
    parser.add_argument('--chain',type=int,default=0);parser.add_argument('--iters',type=int,default=10000);parser.add_argument('--thin',type=int,default=10)
    args=parser.parse_args();globals()[args.mode](args)

"""Post-hoc LTN temperature study; run from repo root. No checkpoint mutation.

Calibration/evaluation partitions assess temperature transfer within an existing
cohort; they are NOT a held-out test of the already-trained VAE. A probability-
level calibration screen uses exact conditional expected count richness. Chosen
settings are evaluated with actual multinomial counts and fresh random draws.
"""
from pathlib import Path
import sys,json,math,argparse,time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from treevae.loader import build_model
from treevae.tree import sample_counts
from treevae.eval_metrics import clr

OUT=ROOT/'outputs/sec331_investigation_20260908'

def logprops(m,psi):
    a=F.logsigmoid(psi)@m.left_mask+F.logsigmoid(-psi)@(m.parent_mask-m.left_mask)
    return a-torch.logsumexp(a,-1,keepdim=True)

def transform(m,mu,eps,spec):
    control,t,c=spec
    psi=mu+eps
    if control=='node': psi=psi/t
    elif control=='residual':psi=mu+eps*t
    lp=logprops(m,psi)
    if control=='leaf':lp=lp/t
    elif control=='tail':
        lc=math.log(c)
        lp=torch.where(lp<lc,lc+(lp-lc)/t,lp)
    return torch.softmax(lp,-1)

def shannon(p):
    p=np.asarray(p,dtype=np.float64)
    return -(p*np.log(np.clip(p,1e-300,None))).sum(-1)

def bc(a,b):
    # Rows are normalized compositions.
    from scipy.spatial.distance import cdist
    return cdist(a,b,'cityblock')*.5

def energy(a,b,metric):
    from scipy.spatial.distance import cdist
    if metric=='aitchison':a,b=clr(a),clr(b);df=lambda x,y:cdist(x,y,'euclidean')
    else:df=bc
    cross=df(a,b).mean();aa=df(a,a);bb=df(b,b)
    return 2*cross-(aa.sum()-np.trace(aa))/(len(a)*(len(a)-1))-(bb.sum()-np.trace(bb))/(len(b)*(len(b)-1))

def expected_richness(p,depth):
    p=p.double().clamp(0,1)
    return (-torch.expm1(depth.double().reshape(-1,1)*torch.log1p(-p))).sum(-1).numpy()

def split_indices(s,seed=981):
    rng=np.random.default_rng(seed);out={}
    for b in np.unique(s):
        idx=np.flatnonzero(s==b);idx=rng.permutation(idx)
        out[int(b)]=(idx[:len(idx)//2],idx[len(idx)//2:])
    return out

def prior_parts(m,b,n,seed):
    torch.manual_seed(seed)
    s=torch.full((n,),b,dtype=torch.long)
    u=m.sample_u_prior(n,torch.device('cpu'));z=m._apply_uz(u,s,sample=True)
    mu,_=m.decode(z,s);eps=m.psi_residual.sample_prior(n,'cpu',cond=m.dec(z))
    depth=m._resolve_depth(n=n,batch_id=b,z=z,s=s).reshape(-1)
    return mu,eps,depth

def posterior_parts(m,x,b,reps,seed):
    torch.manual_seed(seed)
    s=torch.full((len(x),),b,dtype=torch.long);h=m._enc_hidden(x,s)
    mu,lv,fac=m._posterior(h)
    u=m._reparam_q(mu.repeat(reps,1),lv.repeat(reps,1),None if fac is None else fac.repeat(reps,1,1))
    sr=s.repeat(reps);hr=h.repeat(reps,1);z=m._apply_uz(u,sr,h=hr,posterior=True,sample=True)
    psi_mu,_=m.decode(z,sr);em,ev=m.psi_residual.posterior(hr)
    eps=m.psi_residual.sample(em,ev)
    return psi_mu,eps,x.sum(-1).repeat(reps)

def screen(m,bundle,cohort,splits,n=128):
    specs=[('baseline',1.,0.)]
    specs += [(kind,t,0.) for kind in ('node','leaf') for t in (.1,.2,.3,.4,.5,.65,.8,1.2,1.5,2.)]
    specs += [('residual',t,0.) for t in (.25,.5,.75,1.5,2.,3.,4.,6.,8.)]
    specs += [('tail',t,c) for c in (1e-4,1e-3,1e-2) for t in (.1,.2,.3,.5,.7)]
    records=[];xall=bundle['dataset'].counts
    for b,(idx,_) in splits.items():
        rng=np.random.default_rng(1701+b);pick=rng.choice(idx,min(64,len(idx)),replace=False)
        real=(xall[pick]/xall[pick].sum(-1,keepdim=True)).numpy()
        rr=float((xall[idx]>0).sum(-1).float().mean())
        mu,eps,depth=prior_parts(m,b,n,seed=7500+b)
        for spec in specs:
            p=transform(m,mu,eps,spec)
            er=expected_richness(p,depth)
            records.append(dict(cohort=cohort,batch=b,control=spec[0],temperature=spec[1],cutoff=spec[2],
              richness_sq=(float(er.mean())-rr)**2,real_richness=rr,gen_richness=float(er.mean()),
              gen_bray_curtis=energy(real,p[:64].numpy(),'bray'),gen_shannon=float(shannon(p.numpy()).mean())))
    df=pd.DataFrame(records);df.to_csv(OUT/f'{cohort}_temperature_calibration_batches.csv',index=False)
    agg=df.groupby(['control','temperature','cutoff'],as_index=False).mean(numeric_only=True)
    agg.to_csv(OUT/f'{cohort}_temperature_calibration.csv',index=False)
    selected=[('baseline',1.,0.)]
    for kind in ('node','leaf','residual','tail'):
        r=agg[agg.control==kind].sort_values('richness_sq').iloc[0]
        selected.append((kind,float(r.temperature),float(r.cutoff)))
    base_bc=float(agg[agg.control=='baseline'].gen_bray_curtis.iloc[0])
    feasible=agg[agg.gen_bray_curtis<=1.1*base_bc]
    r=feasible.sort_values('richness_sq').iloc[0]
    constrained=(r.control,float(r.temperature),float(r.cutoff))
    if constrained not in selected:selected.append(constrained)
    (OUT/f'{cohort}_temperature_selected.json').write_text(json.dumps(dict(settings=selected,within_10pct_calibration_BC=constrained),indent=2))
    print('SELECTED',cohort,selected,'BC constrained',constrained,flush=True)
    return selected

def confirm(m,bundle,cohort,splits,settings,n=128,seeds=(201,202,203)):
    rows=[];xall=bundle['dataset'].counts;reps=4
    for seed in seeds:
      for b,(_,idx) in splits.items():
        rng=np.random.default_rng(seed*1000+b);rp=rng.choice(idx,min(64,len(idx)),replace=False)
        realcounts=xall[idx];real=(realcounts/realcounts.sum(-1,keepdim=True)).numpy()
        realdist=(xall[rp]/xall[rp].sum(-1,keepdim=True)).numpy()
        realrich=(realcounts>0).sum(-1).numpy()
        pp=rng.choice(idx,min(32,len(idx)),replace=False);xx=xall[pp]
        rpost=(xx/xx.sum(-1,keepdim=True)).numpy();rpostrich=(xx>0).sum(-1).numpy()
        mu,eps,depth=prior_parts(m,b,n,seed=seed*1000+b)
        pmu,peps,pdepth=posterior_parts(m,xx,b,reps,seed=seed*1000+b+400000)
        for kind,t,c in settings:
          p=transform(m,mu,eps,(kind,t,c));torch.manual_seed(seed*1000+b+800000)
          counts=sample_counts(p,depth);gp=(counts/counts.sum(-1,keepdim=True)).numpy();gr=(counts>0).sum(-1).numpy()
          qp=transform(m,pmu,peps,(kind,t,c));torch.manual_seed(seed*1000+b+1200000)
          qc=sample_counts(qp,pdepth).reshape(reps,len(xx),-1)
          q=(qc/qc.sum(-1,keepdim=True)).numpy();qr=(qc>0).sum(-1).numpy()
          presence=qc.numpy()>0;truth=xx.numpy()>0
          ca=clr(rpost);cb=clr(q.reshape(-1,q.shape[-1])).reshape(q.shape)
          rows.append(dict(cohort=cohort,seed=seed,batch=b,control=kind,temperature=t,cutoff=c,
            real_richness=float(realrich.mean()),gen_richness=float(gr.mean()),gen_richness_sd=float(gr.std()),
            real_richness_sd=float(realrich.std()),gen_richness_sq=(gr.mean()-realrich.mean())**2,
            gen_expected_richness=float(expected_richness(p,depth).mean()),
            gen_bray_curtis=energy(realdist,gp[:64],'bray'),gen_aitchison=energy(realdist,gp[:64],'aitchison'),
            gen_shannon_sq=(shannon(real).mean()-shannon(gp).mean())**2,
            gen_prevalence_mse=float(((truth.mean(0)-(counts.numpy()>0).mean(0))**2).mean()),
            gt_richness_sq=float(((qr-rpostrich[None,:])**2).mean()),
            gt_bray_curtis=float((np.abs(q-rpost[None,:,:]).sum(-1)*.5).mean()),
            gt_aitchison=float(np.linalg.norm(cb-ca[None,:,:],axis=-1).mean()),
            gt_shannon_sq=float(((shannon(q)-shannon(rpost)[None,:])**2).mean()),
            gt_false_positive_taxa=float((presence&~truth[None,:,:]).sum(-1).mean()),
            gt_false_negative_taxa=float((~presence&truth[None,:,:]).sum(-1).mean())))
      print('CONFIRM',cohort,'seed',seed,'done',flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/f'{cohort}_temperature_evaluation_batches.csv',index=False)
    agg=df.groupby(['cohort','control','temperature','cutoff'],as_index=False).mean(numeric_only=True)
    agg.to_csv(OUT/f'{cohort}_temperature_evaluation.csv',index=False)
    print(agg[['cohort','control','temperature','cutoff','gen_richness_sq','gen_bray_curtis','gt_richness_sq','gt_bray_curtis']].to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--overwrite',action='store_true');ap.add_argument('--cohorts',default='combined4,combined10,disease_nonnewborn,healthy_nonnewborn,hmc_qc');args=ap.parse_args()
    torch.set_num_threads(2);w=pd.read_csv(OUT/'winners.csv')
    with torch.no_grad():
      for cohort in args.cohorts.split(','):
        if (OUT/f'{cohort}_temperature_evaluation.csv').exists() and not args.overwrite:continue
        r=w[(w.cohort==cohort)&(w.family=='ltn')].iloc[0]
        run=ROOT/'outputs/sec331'/cohort/r.run_name
        ck=torch.load(run/'best_model.pt',map_location='cpu',weights_only=False)
        bundle=torch.load(OUT/f'{cohort}_bundle.pt',map_location='cpu',weights_only=False)
        assert ck['taxa']==bundle['taxa']
        m=build_model(ck,bundle,device='cpu');assert m.psi_dist=='legacy' and not m.zero_inflated and m.sample_mode=='iid'
        splits=split_indices(bundle['dataset'].b_n.numpy())
        start=time.monotonic();settings=screen(m,bundle,cohort,splits);confirm(m,bundle,cohort,splits,settings)
        print('FINISHED',cohort,'seconds',time.monotonic()-start,flush=True)
if __name__=='__main__':main()

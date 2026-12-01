#!/usr/bin/env python
"""Five-seed DM/DTM/LTN comparison using scaled CLR covariance throughout.

The LTN VAE uses the pooled validation-selected schedule. Earlier proportion-F
results and beta=1 LTN comparisons are preserved in their original CSVs.
"""
import argparse,csv,json,logging,sys
from functools import lru_cache
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata,t
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
from thesis_completion_data import OUT,STUDIES,metric,atomic_json,MEASURE
from compare_single_study_methods import ltn_generate
from treevae import dtm_bayes as D
from ltn_gibbs_depth import ess
TABLE=ROOT/'overleaf_upload/thesis/thesis_assets/gibbs_vae_three_studies.tex'
DATA=OUT/'three_studies'

@lru_cache(maxsize=15)
def study_data(study,seed):
    import run_ltn_gibbs_single as R
    return R.load(study,seed)


def rank_split_rhat(x):
    """Maximum rank-normalized and folded split Rhat per parameter."""
    x=np.asarray(x,float);half=x.shape[1]//2
    x=np.concatenate([x[:,:half],x[:,-half:]],axis=0)
    def basic(a):
        n=a.shape[1];W=a.var(1,ddof=1).mean(0);B=n*a.mean(1).var(0,ddof=1)
        return np.sqrt(np.divide((n-1)/n*W+B/n,W,out=np.ones_like(W),where=W>0))
    def normal(a):
        shape=a.shape;flat=a.reshape(-1,shape[-1]);ranks=rankdata(flat,axis=0)
        return ndtri((ranks-.375)/(len(flat)+.25)).reshape(shape)
    return np.maximum(basic(normal(x)),basic(normal(np.abs(x-np.median(x,axis=(0,1))))))


def bayes(study,seed,family,reference):
    root=ROOT/'outputs'/({'dm':'dm_bayes_single','dtm':'dtm_bayes_single','ltn':'ltn_gibbs_three_robust'}[family])/f's{seed}'/study
    if family=='ltn':
        paths=sorted(root.glob('chain*.npz'))
        if len(paths)!=2:return None
        ch=[np.load(p) for p in paths]
        if not all('pg_backend' in c and str(c['pg_backend'])=='robust' for c in ch):return None
    else:
        if not (root/'draws.npz').exists():return None
        ch=None
    fingerprint='|'.join(str(p.stat().st_mtime_ns) for p in (paths if family=='ltn' else [root/'draws.npz']))
    destination=DATA/f'{study}_s{seed}_{family}.json'
    if destination.exists():
        saved=json.loads(destination.read_text())
        if saved.get('fingerprint')==fingerprint and saved.get('measure')==MEASURE and 'cov_prop' in saved:return saved
    import run_ltn_gibbs_single as R
    from cov_debiased import debiased_terms,to_space
    from evaluate_paper_metrics import energy_distance,bray_curtis
    C,test,left,parent,cfg=study_data(study,seed)
    real=C[test]/C[test].sum(1,keepdims=True);depth=int(C[0].sum());rng=np.random.default_rng(7000)
    if family=='ltn':
        n=min(len(c['mu']) for c in ch)
        mu=np.stack([c['mu'][:n] for c in ch]).astype(float)
        omega=np.stack([c['Omega'][:n] for c in ch]).astype(float)
        sd=np.sqrt(np.diagonal(np.linalg.inv(omega),axis1=2,axis2=3))
        diagnostic=np.concatenate([mu,sd],axis=2)
        counts=ltn_generate(dict(mu=mu.reshape(-1,mu.shape[-1]),Omega=omega.reshape(-1,*omega.shape[2:])),500,depth,left,parent,rng)
        large_fraction=float(sum(int(c['pg_large_draws']) for c in ch)/max(1,sum(int(c['pg_observed_draws']) for c in ch)))
    else:
        chains=np.load(root/'draws.npz')['chains'].astype(float)
        diagnostic=np.log(chains) if family=='dm' else chains.reshape(*chains.shape[:2],-1)
        draws=chains.reshape(-1,*chains.shape[2:])
        counts=D.dm_generate(draws,500,depth,rng) if family=='dm' else D.generate(draws,500,depth,left,parent,rng)
        large_fraction=None
    proportions=counts/counts.sum(1,keepdims=True)
    prop=debiased_terms(real,proportions)
    assert prop['n2_off']>0
    result=dict(study=study,seed=seed,family=family,method='Bayes',measure=MEASURE,
        bc=float(energy_distance(real,proportions,bray_curtis,500,np.random.default_rng(7000))),
        cov_clr=float('nan'),cov_prop=float(prop['d2_off']/prop['n2_off']),richness=float(abs((real>0).sum(1).mean()-(proportions>0).sum(1).mean())),
        max_rhat=float(rank_split_rhat(diagnostic).max()),min_ess=float(ess(diagnostic).min()),
        n_train=int((~test).sum()),n_test=int(test.sum()),fingerprint=fingerprint,pg_large_fraction=large_fraction,
        test_ids_sha1=reference)
    DATA.mkdir(parents=True,exist_ok=True);atomic_json(destination,result)
    np.savez_compressed(destination.with_suffix('.npz'),generated_counts=counts)
    return result


def collect():
    import torch
    torch.set_num_threads(4);DATA.mkdir(parents=True,exist_ok=True)
    selected=OUT/'selected_single_study_runs.tsv'
    chosen={}
    if selected.exists():
        chosen={(r['study'],int(r['seed'])):r['run_dir'] for r in csv.DictReader(selected.open(),delimiter='\t')}
    records=[];missing=[]
    for study in STUDIES:
        for seed in range(5):
            for family in ['dm','dtm','ltn']:
                run=chosen.get((study,seed)) if family=='ltn' else f'outputs/hsingle/s{seed}/{study}/hs_{study}_{family}_mlpdec'
                splitfile=ROOT/f'outputs/hsingle/s{seed}/{study}/hs_{study}_ltn_mlpdec/holdout_split.json'
                split=json.loads(splitfile.read_text());reference=split['test_ids_sha1']
                if run:
                    own=ROOT/run/'holdout_split.json'
                    assert json.loads(own.read_text())['test_ids_sha1']==reference
                    a=metric(run,'prior');b=metric(run,'posterior')
                    if a and b:
                        records.append(dict(study=study,seed=seed,family=family,method='VAE',bc=a['bc_energy'],cov_clr=a.get('clr_rel_off',np.nan),cov_prop=a['prop_rel_off'],
                            richness=a['richness_rmse'],posterior_bc=b['bc_paired'],posterior_cov_clr=b.get('clr_rel_off',np.nan),
                            n_train=split['n_train'],n_test=split['n_test'],test_ids_sha1=reference,run_dir=run,measure=MEASURE))
                    else:missing.append(dict(study=study,seed=seed,family=family,method='VAE',reason='CLR score missing'))
                else:missing.append(dict(study=study,seed=seed,family=family,method='VAE',reason='validation-selected schedule not ready'))
                a=bayes(study,seed,family,reference)
                if a:records.append(a)
                else:missing.append(dict(study=study,seed=seed,family=family,method='Bayes',reason='chains missing or unsupported PG backend'))
    frame=pd.DataFrame(records);frame.to_csv(DATA/'per_seed.csv',index=False)
    atomic_json(DATA/'coverage.json',dict(expected=90,scored=len(frame),missing=missing))
    return frame


def concise(values,digits=4):
    values=np.asarray(values,float)
    if len(values)!=5 or not np.isfinite(values).all():return '---'
    mean=values.mean();hw=t.ppf(.975,4)*values.std(ddof=1)/np.sqrt(5)
    return f'{mean:.{digits}f} $\\pm$ {hw:.{digits}f}'


def render(d):
    rows=[]
    for study in STUDIES:
        for family in ['dm','dtm','ltn']:
            group=d[(d.study==study)&(d.family==family)]
            va=group[group.method=='VAE'];ba=group[group.method=='Bayes']
            pair=lambda k:r'\shortstack{'+concise(va[k] if k in va else [])+r'\\'+concise(ba[k] if k in ba else [])+'}'
            rh='---' if len(ba)!=5 else f'{ba.max_rhat.max():.2f}'
            ne='---' if len(ba)!=5 else f'{ba.min_ess.min():.0f}'
            rows.append([study.replace('_',r'\_'),family.upper(),pair('bc'),pair('cov_prop'),pair('richness'),rh,ne])
    selected=OUT/'beta_selection.json';detail='The LTN VAE schedule is awaiting completion of the validation ranking.'
    if selected.exists():
        s=json.loads(selected.read_text());detail='The LTN VAE uses '+s['schedule_label_tex']+' chosen by pooled validation prior BC; the same schedule is applied to all three studies.'
    caption=(r'Three-study prior generation: neural VAE above Bayesian model in each paired cell. '
        r'Means $\pm$ 95\% $t$ confidence-interval half-widths across five matched split seeds. '
        r'Covariance $E_p$ is the scaled debiased squared error on raw compositions. '
        r'LTN VAE uses the pooled-validation-selected $1000\to50$ schedule. '
        r'Dashes indicate incomplete five-seed results; $\widehat R$ and ESS are worst-case diagnostics. VAEs reserve validation rows; Bayesian fits use all non-test rows.')
    lines=[r'\begin{table}[!ht]',r'\centering',r'\footnotesize',r'\setlength{\tabcolsep}{3pt}',r'\caption{'+caption+'}',r'\label{tab:gibbs-vae-three}',r'\resizebox{0.90\textwidth}{!}{%',r'\begin{tabular}{llrrrrr}',r'\toprule',r'Study & Model & BC & Covariance $E_p$ & Richness & $\widehat R$ & ESS \\',r'\midrule']
    lines+=[' & '.join(row)+r' \\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}','}',r'\end{table}']
    TABLE.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--render',action='store_true');args=parser.parse_args()
    frame=collect()
    if args.render:render(frame)

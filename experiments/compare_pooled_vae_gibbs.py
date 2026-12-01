#!/usr/bin/env python
"""Matched held-out pooled VAE versus single-study Bayesian generation.

No fitting: two studies, seeds 0--2, pooled DTM beta=1 and the pooled
validation-selected LTN checkpoint. The evaluation IDs must be held out of
both the pooled and single-study training sets. All methods use the same
real counts, taxa, depth, metrics and predictive sample size within a cell.
"""
import argparse,hashlib,json,logging,sys
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import t
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'experiments'),str(ROOT/'src')]
from thesis_completion_data import OUT,atomic_json
from treevae import load_bundle,dtm_bayes as D
from treevae.holdout import bundle_split,ids_digest
from evaluate_cov_frobenius import load_run,cov_terms
from evaluate_paper_metrics import energy_distance,bray_curtis
from cov_debiased import debiased_terms,to_space
from compare_single_study_methods import ltn_generate
from compare_gibbs_vae_large import rank_split_rhat
from ltn_gibbs_depth import ess

DATA=OUT/'pooled_vs_gibbs_two_studies'
STUDIES=['LifeLinesDeep_2016','AsnicarF_2021']
SEEDS=range(3)
METHODS=['Pooled DTM','Pooled LTN','Single-study DM','Single-study DTM','Single-study LTN']
POOLED_LTN='outputs/beta_schedules/s{seed}/healthy_ltn_b100_to10_h300_d100'
TABLE=ROOT/'overleaf_upload/thesis/thesis_assets/gibbs_vae_three_studies.tex'


def digest(ids):
    return hashlib.sha1('\n'.join(sorted(ids)).encode()).hexdigest()


def score(real,counts):
    assert counts.shape==(500,137) and np.all(counts>=0)
    assert np.all(counts.sum(1)==100000)
    gen=counts/counts.sum(1,keepdims=True)
    raw=debiased_terms(real,gen)
    clr=debiased_terms(to_space(real,'clr'),to_space(gen,'clr'))
    assert raw['n2_off']>0 and clr['n2_off']>0
    return dict(bc=float(energy_distance(real,gen,bray_curtis,500,np.random.default_rng(7000))),
        richness=float(abs((real>0).sum(1).mean()-(gen>0).sum(1).mean())),
        F_prop=cov_terms(real,gen,False)['offdiag_rel'],
        # the same plug-in normalized distance, on CLR coordinates (zeros clipped at 1e-6)
        F_clr=cov_terms(to_space(real,'clr'),to_space(gen,'clr'),False)['offdiag_rel'],
        E_prop=raw['d2_off']/raw['n2_off'],E_clr=clr['d2_off']/clr['n2_off'])


def collect():
    torch.set_num_threads(4);DATA.mkdir(parents=True,exist_ok=True)
    selected=json.loads((OUT/'beta_selection.json').read_text())
    cache=OrderedDict();singles={};records=[]
    args=argparse.Namespace(tail_temp=1.,tail_cutoff=.001,min_batch_n=4,require_holdout=True)
    for seed in SEEDS:
        models={}
        runs={'Pooled DTM':f'outputs/full_healthy_factorial/s{seed}/healthy_dtm_studyon_neural',
              # Author's Section 4 schedule: 100->10, hold 300, 100 epochs/decade.
              'Pooled LTN':POOLED_LTN.format(seed=seed)}
        for method,run in runs.items():
            models[method]=load_run(ROOT/run,cache,args,logging.getLogger('pooled'))
        _,pool,_,_,_,ptest=models['Pooled DTM']
        assert float(models['Pooled DTM'][4]['beta'])==1
        ltn_cfg=models['Pooled LTN'][4]
        assert ltn_cfg['beta']==10 and ltn_cfg['beta_start']==100 and ltn_cfg['beta_schedule']=='anneal_down'
        assert ltn_cfg['beta_hold_epochs']==300 and ltn_cfg['beta_ladder_epochs_per_decade']==100
        pids=np.asarray(pool['metadata'].index).astype(str)
        for study in STUDIES:
            single_run=ROOT/f'outputs/hsingle/s{seed}/{study}/hs_{study}_ltn_mlpdec'
            cfg=json.loads((ROOT/f'configs/treevae/hsingle/cmd/s{seed}__hs_{study}_ltn_mlpdec.json').read_text())
            if study not in singles:singles[study]=load_bundle(cfg,ROOT)
            single=singles[study]
            _,stest,sids=bundle_split(single,cfg['holdout'])
            assert ids_digest(sids,stest)==json.loads((single_run/'holdout_split.json').read_text())['test_ids_sha1']
            assert pool['taxa']==single['taxa'] and np.array_equal(pool['left_mask'],single['left_mask'])
            mask=ptest & (pool['metadata']['study_name'].to_numpy()==study) & np.isin(pids,sids[stest])
            idx=np.flatnonzero(mask);assert len(idx)>=15
            ids=pids[idx];assert set(ids).issubset(set(sids[stest]))
            real_counts=pool['dataset'].counts[idx].numpy().astype(float)
            assert np.all(real_counts.sum(1)==100000)
            real=real_counts/real_counts.sum(1,keepdims=True)
            batch=np.unique(pool['dataset'].b_n[idx].numpy());assert len(batch)==1
            np.savez_compressed(DATA/f'{study}_s{seed}_reference.npz',counts=real_counts,sample_ids=ids)
            common=dict(study=study,seed=seed,n_test=len(idx),test_ids_sha1=digest(ids),
                n_pooled_test=int((ptest & (pool['metadata']['study_name'].to_numpy()==study)).sum()),
                n_single_test=len(stest),n_generated=500,depth=100000,
                reference='Pooled observed counts on intersection of held-out sample IDs',
                clr_eps=1e-6)
            for method in METHODS:
                diag={};source=[]
                if method.startswith('Pooled'):
                    model,b,_,_,_,test=models[method]
                    bids=np.asarray(b['metadata'].index).astype(str)
                    assert np.array_equal(bids,pids) and np.array_equal(test,ptest)
                    assert b['taxa']==pool['taxa']
                    torch.manual_seed(7000)
                    with torch.inference_mode():
                        counts=model.generate(batch_id=int(batch[0]),n=500,mode='prior',return_counts=True)[1].numpy()
                    source=[ROOT/runs[method]/'best_model.pt']
                    ntrain=int((~test).sum())
                else:
                    family=method.split()[-1].lower()
                    base=ROOT/'outputs'/({'ltn':'ltn_gibbs_three_robust'}.get(family,f'{family}_bayes_single'))/f's{seed}'/study
                    rng=np.random.default_rng(7000)
                    if family=='ltn':
                        source=sorted(base.glob('chain*.npz'));assert len(source)==2
                        chains=[np.load(p) for p in source]
                        assert all(str(c['pg_backend'])=='robust' for c in chains)
                        n=min(len(c['mu']) for c in chains)
                        mu=np.stack([c['mu'][:n] for c in chains]).astype(float)
                        omega=np.stack([c['Omega'][:n] for c in chains]).astype(float)
                        sd=np.sqrt(np.diagonal(np.linalg.inv(omega),axis1=-2,axis2=-1))
                        diagnostics=np.concatenate([mu,sd],axis=-1)
                        counts=ltn_generate(dict(mu=mu.reshape(-1,mu.shape[-1]),Omega=omega.reshape(-1,*omega.shape[2:])),
                            500,100000,single['left_mask'].numpy(),single['parent_mask'].numpy(),rng)
                        ntrain=int(chains[0]['n_train'])
                    else:
                        source=[base/'draws.npz'];chains=np.load(source[0])['chains'].astype(float)
                        diagnostics=np.log(chains) if family=='dm' else chains.reshape(*chains.shape[:2],-1)
                        draws=chains.reshape(-1,*chains.shape[2:])
                        counts=D.dm_generate(draws,500,100000,rng) if family=='dm' else D.generate(draws,500,100000,single['left_mask'].numpy(),single['parent_mask'].numpy(),rng)
                        ntrain=len(sids)-len(stest)
                    diag=dict(max_rhat=float(rank_split_rhat(diagnostics).max()),min_ess=float(ess(diagnostics).min()))
                rec=dict(common,method=method,n_train=ntrain,**score(real,counts),**diag,
                    source_files=[str(p.relative_to(ROOT)) for p in source],
                    source_mtime_ns=[p.stat().st_mtime_ns for p in source])
                path=DATA/f'{study}_s{seed}_{method.replace(" ","_")}'
                atomic_json(path.with_suffix('.json'),rec);np.savez_compressed(path.with_suffix('.npz'),generated_counts=counts)
                records.append(rec);print(study,seed,method,'n_test',len(idx),'BC',rec['bc'],flush=True)
    frame=pd.DataFrame(records);assert len(frame)==30
    for _,g in frame.groupby(['study','seed']):
        assert len(g)==5 and g.test_ids_sha1.nunique()==1 and g.n_test.nunique()==1
    frame.to_csv(DATA/'per_seed.csv',index=False)
    atomic_json(DATA/'coverage.json',dict(expected=30,scored=len(frame),studies=STUDIES,seeds=list(SEEDS),
        no_refits=True,pooled_ltn=POOLED_LTN,pooled_ltn_beta=10,pooled_ltn_beta_start=100,
        evaluation='Intersection of held-out IDs for pooled and single-study fits; same pooled observed counts for every method'))
    return frame


def ci(values,digits=3):
    a=np.asarray(values,float);assert len(a)==3 and np.isfinite(a).all()
    return f'{a.mean():.{digits}f}'+r' $\pm$ '+f'{t.ppf(.975,2)*a.std(ddof=1)/np.sqrt(3):.{digits}f}'


def render(frame):
    assert len(frame)==30
    caption=(r'Pooled healthy-cohort VAEs versus single-study Bayesian models: prior predictive generation. '
        r'Means $\pm$ 95\% $t$ confidence-interval half-widths across seeds 0--2; 500 generated samples per seed, 137 taxa and 100,000 reads. '
        r'DTM VAE uses $\beta=1$; LTN VAE uses $100\to10$ (hold 300 epochs; 100 epochs/decade). '
        r'All methods use the same samples held out of both training sets. '
        r'$F_p$ is the normalized off-diagonal Frobenius distance on proportions. '
        )
    lines=[r'\begin{table}[!ht]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{2.5pt}',
        r'\caption{'+caption+'}',r'\label{tab:gibbs-vae-three}',r'\resizebox{0.80\textwidth}{!}{%',
        r'\begin{tabular}{@{}lrrr@{}}',r'\toprule',
        r'Model & BC & Richness & $F_p$ \\',r'\midrule']
    for study in STUDIES:
        g=frame[frame.study==study]
        sizes=g.drop_duplicates('seed').sort_values('seed').n_test.tolist()
        lines.append(r'\multicolumn{4}{l}{\textit{'+study.replace('_',r'\_')+'}'+r' ($n_{\rm test}='+','.join(map(str,sizes))+r'$)} \\')
        for method in METHODS:
            s=g[g.method==method].sort_values('seed');assert list(s.seed)==[0,1,2]
            label=method.replace('Single-study ','Bayesian ')
            lines.append(' & '.join([label,*[ci(s[k],2 if k=='richness' else 4 if k=='bc' else 3) for k in ['bc','richness','F_prop']]])+r' \\')
        lines.append(r'\midrule')
    lines[-1]=r'\bottomrule'
    lines += [r'\end{tabular}','}',r'\end{table}']
    TABLE.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--render',action='store_true');ap.add_argument('--build',action='store_true');ap.add_argument('--reuse',action='store_true');a=ap.parse_args()
    data=pd.read_csv(DATA/'per_seed.csv') if a.reuse else collect()
    if a.render:render(data)
    if a.build:
        from publish_beta_schedule_sweep import build
        build()

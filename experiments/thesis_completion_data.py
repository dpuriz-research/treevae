"""Shared provenance, score lookup, and beta inventory for thesis completion."""
import csv,json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'outputs/thesis_completion_20261110'
MEASURE='covd_v1_debiased_unique_pairs'
STUDIES=['LifeLinesDeep_2016','AsnicarF_2021','ZeeviD_2015']


def atomic_json(path,data):
    import os
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.'+str(os.getpid()));tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def beta_cases():
    """All four bounded Gaussian rounds and the already authorized prior grid."""
    records=[]
    for name in ['beta_schedule_sweep','beta_schedule_r2','beta_schedule_r3','beta_schedule_r4','beta_prior_sweep']:
        path=ROOT/'experiments'/f'{name}_runs.tsv'
        if not path.exists():continue
        for r in csv.DictReader(path.open(),delimiter='\t'):
            cfg=json.loads((ROOT/r['config']).read_text())
            family=r.get('family','ltn');prior=r.get('prior','gaussian')
            # Canceled Dirichlet fits stay canceled; reuse completed scores only.
            if prior=='dirichlet':
                run=ROOT/r['run_dir']
                if not (metric(run,'prior') and metric(run,'posterior') and (run/'metrics_beta_validation.json').exists()):continue
            r.update(family=family,prior=prior,seed=int(r['seed']),round=name,
                     beta_schedule=cfg.get('beta_schedule','linear'),target=float(cfg['beta']),
                     start=float(cfg.get('beta_start',cfg['beta'])),hold_epochs=int(cfg.get('beta_hold_epochs',0)),
                     epochs_per_decade=int(cfg.get('beta_ladder_epochs_per_decade',0)),
                     schedule_arm=r.get('schedule_arm',r['arm']))
            records.append(r)
    # The matched 3,000-epoch Gaussian controls precede the anneal-down grid.
    for seed in range(5):
        for arm,target in [('base',1),('beta10_ladder',10),('beta100_ladder',100),('beta1000_ladder',1000)]:
            run=f'outputs/pseudocount/s{seed}/healthy_ltn_pc0' if arm=='base' else f'outputs/beta/s{seed}/healthy_ltn_{arm}'
            records.append(dict(run_dir=run,arm=arm,schedule_arm=arm,seed=seed,family='ltn',prior='gaussian',round='controls',
                target=target,start=target,hold_epochs=0,epochs_per_decade=0,beta_schedule='linear' if target==1 else 'log_ladder'))
    result={}
    for r in records:
        # Reused Gaussian DTM runs occur in both inventories only once.
        result.setdefault(r['run_dir'],r)
    return list(result.values())


def metric(run,mode='prior',sampling='stochastic',temp=1.,cutoff=.001):
    """Return a compatible current debiased raw-proportion score."""
    run=ROOT/run if not Path(run).is_absolute() else Path(run)
    if sampling!='stochastic':names=[f'metrics_covd_{mode}_{sampling}.json']
    elif temp!=1.:names=[f'metrics_covd_{mode}_T{temp:g}_c{cutoff:g}.json']
    else:names=[f'metrics_covd_pc_{mode}.json',f'metrics_covd_{mode}.json']
    for name in names:
        path=run/name
        if not path.exists():continue
        weights=run/'best_model.pt'
        if weights.exists() and path.stat().st_mtime<weights.stat().st_mtime:continue
        try:d=json.loads(path.read_text())
        except (OSError,ValueError):continue
        if d.get('measure')!=MEASURE or d.get('mode')!=mode:continue
        if d.get('sampling','stochastic')!=sampling:continue
        if abs(d.get('clr_eps',1e-6)-1e-6)>1e-15:continue
        if abs(d.get('tail_temp',1.)-temp)>1e-10:continue
        if temp!=1. and abs(d.get('tail_cutoff',.001)-cutoff)>1e-12:continue
        if not np.isfinite(d.get('prop_rel_off',np.nan)):continue
        return d
    return None


def attach_covd(row,paper_path):
    """Bridge aggregated CLR scores to the existing primary table renderers."""
    p=Path(paper_path);suffix=p.stem[len('metrics_paper'):]
    if suffix.startswith('_test'):suffix=suffix[5:]
    combined=p.parent/('metrics_covd'+suffix+'.json')
    if combined.exists():
        d=json.loads(combined.read_text())
        if d.get('measure')==MEASURE:
            row.update({k:v for k,v in d.items() if k.startswith(('gen_clr_','gt_clr_','gen_ref_'))})
            return row
    import re
    match=re.fullmatch(r'_T([\d.e+-]+)_c([\d.e+-]+)',suffix)
    temp,cutoff=(float(match[1]),float(match[2])) if match else (1.,.001)
    for mode,prefix in [('prior','gen_'),('posterior','gt_')]:
        d=metric(p.parent,mode,temp=temp,cutoff=cutoff)
        if d is not None:
            row[prefix+'clr_rel_off']=d['clr_rel_off']
            if mode=='prior':
                for ref in ['train','shuffled']:
                    row['gen_ref_'+ref+'_clr_rel_off']=d.get('ref_'+ref+'_clr_rel_off')
    return row


def overlay_frame(frame):
    """Attach CLR values to supplementary per-seed rows without changing sources."""
    frame=frame.copy();prior=[];posterior=[]
    for r in frame.to_dict('records'):
        sampling=r.get('sampling','stochastic')
        if not isinstance(sampling,str):sampling='stochastic'
        temp=r.get('tail_temp',1.);cutoff=r.get('tail_cutoff',.001)
        if not np.isfinite(temp):temp=1.
        if not np.isfinite(cutoff):cutoff=.001
        a=metric(r['run_dir'],'prior',sampling,float(temp),float(cutoff))
        b=metric(r['run_dir'],'posterior',sampling,float(temp),float(cutoff))
        prior.append(np.nan if a is None else a['clr_rel_off'])
        posterior.append(np.nan if b is None else b['clr_rel_off'])
    frame['gen_clr_rel_off']=prior;frame['gt_clr_rel_off']=posterior
    return frame

#!/usr/bin/env python
"""Complete missing CLR scores and independent validation scores, without refits."""
import argparse,csv,hashlib,json,logging,sys
from collections import OrderedDict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
from thesis_completion_data import OUT,atomic_json,beta_cases,metric,MEASURE
from thesis_scope import covariance_excluded


def validation(run,cache):
    import torch
    import evaluate_cov_frobenius as C
    import cov_debiased as CD
    from evaluate_paper_metrics import energy_distance,bray_curtis
    args=argparse.Namespace(tail_temp=1.,tail_cutoff=.001,min_batch_n=4,require_holdout=True)
    m,b,batches,_,cfg,test=C.load_run(run,cache,args,logging.getLogger('validation'))
    assert cfg.get('sample_mode','iid')=='iid' and not cfg.get('subsample') and not cfg.get('ood_filter')
    non_test=np.flatnonzero(~test);n_val=int(len(non_test)*cfg['val_frac'])
    generator=torch.Generator().manual_seed(cfg.get('train_seed',cfg['seed']))
    permutation=torch.randperm(len(non_test),generator=generator).numpy()
    idx=non_test[permutation[len(non_test)-n_val:]]
    assert not test[idx].any()
    counts=b['dataset'].counts;study=b['dataset'].b_n.numpy();rows=[]
    for bid in np.unique(study[idx]):
        selected=idx[study[idx]==bid]
        if len(selected)<4:continue
        real=counts[selected].numpy().astype(float);real/=real.sum(1,keepdims=True)
        torch.manual_seed(17000+int(bid))
        with torch.inference_mode():generated=m.generate(batch_id=int(bid),n=500,mode='prior',return_counts=True)[1].numpy().astype(float)
        generated/=generated.sum(1,keepdims=True)
        terms=CD.debiased_terms(real,generated)
        rows.append(dict(study=int(bid),n=len(real),bc=energy_distance(real,generated,bray_curtis,500,np.random.default_rng(17000+int(bid))),**terms))
    assert rows
    ids=np.asarray(b['metadata'].index).astype(str)
    return dict(eval_split='validation',criterion='equal-study prior Bray-Curtis energy; no test score used in final ranking',
        n_validation=n_val,n_studies=len(rows),validation_ids_sha1=hashlib.sha1('\n'.join(sorted(ids[idx])).encode()).hexdigest(),
        test_ids_sha1=hashlib.sha1('\n'.join(sorted(ids[test])).encode()).hexdigest(),
        bc=float(np.mean([r['bc'] for r in rows])),cov_prop=float(sum(r['d2_off'] for r in rows)/sum(r['n2_off'] for r in rows)),
        validation_subset_provenance='Exact iid training random_split recreated from non-test rows and train_seed; >=4 validation rows/study',
        per_study=rows)


def plan():
    jobs=[]
    for r in beta_cases():
        for mode in ['prior','posterior','validation']:
            jobs.append(dict(run_dir=r['run_dir'],mode=mode,family=r['family'],sampling='stochastic',temp=1.,cutoff=.001))
    # Only the retained primary experiments and settings already specified.
    import re
    rows=list(csv.DictReader((ROOT/'experiments/thesis_rcc_key_runs.tsv').open(),delimiter='\t'))
    for r in rows:
        settings={(1.,.001)}
        for tag in r['tags'].split(','):
            match=re.fullmatch(r'temp_T([\d.]+)_c([\d.e-]+)',tag)
            if match and float(match[1])!=1.:settings.add((float(match[1]),float(match[2])))
        for temp,cutoff in settings:
            for mode in ['prior','posterior']:
                jobs.append(dict(run_dir=r['run_dir'],mode=mode,family='',sampling='stochastic',temp=temp,cutoff=cutoff))
    return list({(r['run_dir'],r['mode'],r['sampling'],r['temp'],r['cutoff']):r for r in jobs}.values())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--task',type=int,default=0);parser.add_argument('--tasks',type=int,default=16)
    parser.add_argument('--scope',choices=['beta','primary','all'],default='all');args=parser.parse_args()
    import torch,pandas as pd
    import cov_debiased as CD
    torch.set_num_threads(1);cache=OrderedDict();rows=plan()
    beta_runs={r['run_dir'] for r in beta_cases()}
    if args.scope=='beta':rows=[r for r in rows if r['run_dir'] in beta_runs]
    elif args.scope=='primary':rows=[r for r in rows if r['run_dir'] not in beta_runs]
    rows=sorted(rows,key=lambda r:(r['run_dir'],r['mode']))[args.task::args.tasks]
    missing=[];failed=[];scored=0
    for row in rows:
        run=ROOT/row['run_dir']
        if covariance_excluded(row['run_dir']):continue
        if not (run/'best_model.pt').exists():missing.append(row);continue
        try:
            if row['mode']=='validation':
                dest=run/'metrics_beta_validation.json'
                if not dest.exists():atomic_json(dest,validation(run,cache));scored+=1
                continue
            if metric(run,row['mode'],row['sampling'],row['temp'],row['cutoff']) is not None:continue
            tag=row['mode']
            if row['temp']!=1.:tag+=f'_T{row["temp"]:g}_c{row["cutoff"]:g}'
            result,studies=CD.score(run,row['mode'],row['temp'],row['cutoff'],row['sampling'],row['family'],cache,logging.getLogger('completion'))
            dest=run/f'metrics_covd_{tag}.json';atomic_json(dest,result)
            pd.DataFrame(studies).to_csv(dest.with_suffix('.csv'),index=False);scored+=1
        except Exception as exc:
            logging.exception('FAILED %s',row);failed.append(dict(row,error=str(exc)))
    atomic_json(OUT/f'coverage_{args.scope}_{args.task}.json',dict(scope=args.scope,task=args.task,scored=scored,missing_checkpoints=missing,failures=failed))
    print(args.scope,args.task,'scored',scored,'missing checkpoints',len(missing),'failed',len(failed),flush=True)
    if failed:raise SystemExit(1)


if __name__=='__main__':main()

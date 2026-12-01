#!/usr/bin/env python
"""One common-prior full-cohort factorial grid; incomplete five-seed cells are dashes."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import pandas as pd
from render_overleaf_matrices import matrix,means
ROOT=Path(__file__).resolve().parent.parent;DATA=ROOT/'outputs/thesis_supplements/data';ASSETS=ROOT/'overleaf_upload/thesis/thesis_assets'
plan=list(csv.DictReader((ROOT/'experiments/full_healthy_factorial_runs.tsv').open(),delimiter='\t'))
records=[];sources=[];split_ids={}
for row in plan:
 run=ROOT/row['run_dir'];cfg=json.loads((ROOT/row['config']).read_text())
 assert cfg['u_prior']=='learned_gaussian' and cfg['count_depth']==100000
 split_path=run/'holdout_split.json'
 if split_path.exists():
  split=json.loads(split_path.read_text());assert split['n_rows']==7433 and len(split['n_test_per_batch'])==36
  assert split_ids.setdefault(int(row['seed']),split['test_ids_sha1'])==split['test_ids_sha1']
 for mode in (['stochastic','output_mean_counts','direct'] if row['study']=='on' and row['decoder']=='neural' else ['stochastic']):
  rec=dict(family=row['family'],study=row['study'],decoder=row['decoder'],seed=int(row['seed']),sampling=mode,run_dir=row['run_dir'],complete=False)
  suffix='' if mode=='stochastic' else '_'+mode
  path=run/('metrics_factorial_prior_test'+suffix+'.json')
  if path.exists():
   payload=path.read_bytes();d=json.loads(payload);assert d['train_seed']==int(row['seed']) and d['n_batches_scored']==36
   rec.update(d);rec['complete']=True;sources.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(payload).hexdigest()))
  elif mode=='stochastic' and row['reused']=='true':
   pp=[run/f'metrics_{suite}_test.json' for suite in ['paper','cov','mmd']]
   if all(p.exists() for p in pp):
    for p in pp:
     payload=p.read_bytes();d=json.loads(payload);assert d['train_seed']==int(row['seed']) and d['eval_split']=='test'
     rec.update({k.replace('_richness_sq','_richness_mse'):v for k,v in d.items() if k.startswith('gen_') and isinstance(v,(float,int))})
     sources.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(payload).hexdigest()))
    rec['complete']=True
  records.append(rec)
df=pd.DataFrame(records);df['score_suites_complete']=df.complete;df.to_csv(DATA/'full_healthy_factorial_per_seed.csv',index=False)
F=['dm','dtm','ln','ltn','pln','plntree'];labels=dict(zip(F,['DM','DTM','LN','LTN','PLN','PLN--Tree']))
rows=[]
for fam in F:
 for study in ['on','off']:
  for dec in ['neural','nonneural']:
   g=df[(df.family==fam)&(df.study==study)&(df.decoder==dec)&(df.sampling=='stochastic')]
   rows.append(([labels[fam],study,'on' if dec=='neural' else 'off'],[means(g)],fam))
matrix('new_healthy_factorial.tex','Study conditioning and neural decoding.',
 '36 healthy studies, 7,433 samples; 100k reads. One learned Gaussian prior family throughout; PLN--Tree nonneural arms are not defined.',
 'tab:new-healthy-factorial',['Decoder','Study','Neural map'],['Healthy'],rows,lambda x:x[0],prior_only=True)
p=ASSETS/'new_healthy_factorial.tex';s=p.read_text()
for study in ['on','off']:s=s.replace('PLN--Tree & '+study+' & off & ---', 'PLN--Tree & '+study+' & off & N/A')
p.write_text(s)
rows=[]
for fam in F:
 for mode,label in [('stochastic','Stochastic'),('output_mean_counts','Output noise off'),('direct','Output/count noise off')]:
  g=df[(df.family==fam)&(df.study=='on')&(df.decoder=='neural')&(df.sampling==mode)]
  rows.append(([labels[fam],label],[means(g)],fam))
matrix('new_healthy_sampling.tex','Stochastic and deterministic sampling.',
 'The same conditioned neural checkpoints; latent draws retained. Output noise is removed before count sampling; direct compositions also remove the count draw.',
 'tab:new-healthy-sampling',['Decoder','Sampling'],['Healthy'],rows,lambda x:x[0],prior_only=True)
status=dict(expected_new_fits=100,reused_fits=10,planned_fits=110,complete_score_cells=int(df.complete.sum()),expected_score_cells=170,prior_family='learned Gaussian, common to all factorial cells',nonneural_plntree='not defined',cohort='full 36-study healthy',deterministic='fixed output link / chain locations and no count draw; latent remains random')
(DATA/'full_healthy_factorial_status.json').write_text(json.dumps(status,indent=2)+'\n');(DATA/'full_healthy_factorial_provenance.json').write_text(json.dumps(dict(sources=sources),indent=2)+'\n')
print(status)

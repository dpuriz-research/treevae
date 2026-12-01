#!/usr/bin/env python
"""Collect only completed HMC suites; display complete five-seed model groups."""
from pathlib import Path
import csv,hashlib,json
import pandas as pd
from render_overleaf_matrices import matrix,means,MEASURES
ROOT=Path(__file__).resolve().parent.parent;DATA=ROOT/'outputs/thesis_supplements/data'
plan=list(csv.DictReader((ROOT/'experiments/hmc_uncond_runs.tsv').open(),delimiter='\t'))
records=[];sources=[];splits={}
family={'dm_flat':'dm','dm_tree':'dtm','flat':'ln','tree':'ltn','pln':'pln','pln_tree':'plntree'}
for r in plan:
 cfg=json.loads((ROOT/r['config']).read_text());run=ROOT/r['run_dir'];seed=int(r['seed'])
 row=dict(run_dir=r['run_dir'],family=family[cfg['model']],arm=r['arm'],seed=seed,score_suites_complete=False)
 split=json.loads((run/'holdout_split.json').read_text());assert split['n_rows']==109443 and len(split['n_test_per_batch'])==322
 assert splits.setdefault(seed,split['test_ids_sha1'])==split['test_ids_sha1']
 have=[]
 for suite in ['paper','cov','mmd']:
  p=run/f'metrics_{suite}_test.json';valid=p.exists()
  if valid:
   payload=p.read_bytes();d=json.loads(payload)
   assert d['eval_split']=='test' and d['train_seed']==seed and d['n_eval_rows']==split['n_test']
   for prefix in ['gen','gt']:
    if prefix+'_richness_sq' in d:
     assert abs(d[prefix+'_richness_rmse']**2-d[prefix+'_richness_sq'])<=1e-7*max(1,d[prefix+'_richness_sq'])
   if suite=='cov':assert d['K']==130
   row.update({k.replace('_richness_sq','_richness_mse'):v for k,v in d.items() if k.startswith(('gen_','gt_')) and isinstance(v,(float,int))})
   sources.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(payload).hexdigest()))
  have.append(valid)
 row['score_suites_complete']=all(have);records.append(row)
df=pd.DataFrame(records);df.to_csv(DATA/'hmc_unconditional_per_seed.csv',index=False)
labels={'dm':'DM','dtm':'DTM','ln':'LN','ltn':'LTN','pln':'PLN','plntree':'PLN--Tree'}
arms=[(f,'neural_standard','Neural; standard prior') for f in labels]+[('ltn','neural_learned','Neural; learned prior'),('ltn','nonneural_learned','Nonneural; learned prior')]
rows=[([labels[f],label],[means(df[(df.family==f)&(df.arm==a)])],'all') for f,a,label in arms]
matrix('new_hmc_unconditional.tex','HMC unconditional comparison.','Observed depths; 109,443 samples, 322 studies, 130 genera.','tab:new-hmc-unconditional',['Decoder','Generator/prior'],['HMC'],rows,lambda labels:'all')
p=ROOT/'overleaf_upload/thesis/thesis_assets/new_hmc_unconditional.tex';s=p.read_text().replace('cmdtint','hmctint').replace('cMD --- shotgun, species','HMC --- 16S, genus');p.write_text(s)
status=dict(expected_fits=40,full_suites_complete=int(df.score_suites_complete.sum()),complete_five_seed_groups=int(sum(df[(df.family==f)&(df.arm==a)].score_suites_complete.sum()==5 for f,a,_ in arms)),all_complete=bool(df.score_suites_complete.all()))
(DATA/'hmc_unconditional_status.json').write_text(json.dumps(status,indent=2)+'\n')
(DATA/'hmc_unconditional_provenance.json').write_text(json.dumps(dict(sources=sources),indent=2)+'\n')
print(status)

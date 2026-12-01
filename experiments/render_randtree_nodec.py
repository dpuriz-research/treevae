#!/usr/bin/env python
"""Render available matched nonneural tree-control scores; dash incomplete groups."""
from pathlib import Path
import csv,json,math
from render_overleaf_matrices import matrix,COHORTS
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'outputs/thesis_supplements/data'
rows=list(csv.DictReader((ROOT/'experiments/randtree_nodec_runs.tsv').open(),delimiter='\t'))
records=[];done=0;table=[]
for arm,label in [('phylo','Phylogenetic labels'),('random','Shuffled labels')]:
 values=[]
 for cohort,_ in COHORTS:
  selected=[r for r in rows if r['arm']==cohort+'/'+arm];scores=[]
  for r in selected:
   path=ROOT/r['run_dir']/'metrics_prior_test.json'
   if not path.exists():continue
   d=json.loads(path.read_text());assert d['eval_split']=='test' and d['generation_mode']=='prior'
   assert d['train_seed']==int(r['seed'])
   for key in ['gen_bray_curtis','gen_richness_sq','gen_richness_rmse','gen_cov_offdiag','gen_mmd2_clr']:assert math.isfinite(d[key]),(path,key)
   assert math.isclose(d['gen_richness_rmse']**2,d['gen_richness_sq'],rel_tol=1e-9)
   scores.append(d);done+=1;records.append(dict(run_dir=r['run_dir'],**d))
  if len(scores)==5:
   cell={k:sum(d[k] for d in scores)/5 for k in ['gen_bray_curtis','gen_richness_rmse','gen_cov_offdiag','gen_mmd2_clr']}
   cell['gen_richness_mse']=sum(d['gen_richness_sq'] for d in scores)/5;values.append(cell)
  else:values.append(None)
 table.append(([label],values,'tree labels'))
matrix('new_randtree_nodec.tex','Nonneural LTN tree-label control.',
 'Nonneural decoding; original study map, covariance and standard prior; 100k reads.',
 'tab:new-randtree-nodec',['Tree'],[c[1] for c in COHORTS],table,lambda labels:'all',prior_only=True)
(DATA/'randtree_nodec_status.json').write_text(json.dumps(dict(expected_fits=40,scored_fits=done,complete=done==40,decoder='none',randomization='tip labels; topology fixed',training_scoring_manifest='experiments/randtree_nodec_runs.tsv',scoring_threads=1),indent=2)+'\n')
if records:
 import pandas as pd
 pd.DataFrame(records).to_csv(DATA/'randtree_nodec_per_seed.csv',index=False)
print('Nonneural tree-control scores:',done,'/40')

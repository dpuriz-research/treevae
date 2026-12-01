#!/usr/bin/env python
"""Collect fixed-link covariance controls; keep partial groups dashed."""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from render_overleaf_matrices import matrix

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'outputs/thesis_supplements/data'
manifest=list(csv.DictReader((ROOT/'experiments/covariance_nodec_runs.tsv').open(),delimiter='\t'))
old=pd.read_csv(DATA/'noz_mini_per_seed.csv')
old=old[(old.cohort_arm=='lld_noz')&(old.cell=='dm')].set_index('seed')
records=[];sources=[]
for row in manifest:
    path=ROOT/row['run_dir']/'metrics_covariance_nodec.json'
    if not path.exists():continue
    d=json.loads(path.read_text())
    assert d['decoder']=='none' and d['neural_generation_parameters']==0 and d['unconditional']
    assert d['u_prior']=='learned_gaussian' and d['train_seed']==int(row['seed'])
    assert d['eval_split']=='test' and d['threads']==1 and d['count_depth']=='n_reads'
    assert d['n_samples']==1135 and d['K']==138 and d['n_batches']==1
    assert d['cell']==row['cell'] and d['family']==row['family']
    assert math.isclose(d['gen_richness_rmse']**2,d['gen_richness_mse'],rel_tol=1e-10)
    for key in ['base_zero_cov','base_colperm','base_train_rows']:
        assert math.isclose(d[key],old.loc[int(row['seed']),key],rel_tol=1e-12),('Changed baseline',row,key)
    for key in ['gen_bray_curtis','gen_richness_mse','gen_cov_offdiag','gen_mmd2_clr']:
        assert math.isfinite(d[key]),(path,key)
    records.append(dict(run_dir=row['run_dir'],seed=int(row['seed']),**d))
    for source in [path,ROOT/row['config']]:
        sources.append(dict(path=str(source.relative_to(ROOT)),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
df=pd.DataFrame(records)
df.to_csv(DATA/'covariance_nodec_per_seed.csv',index=False)
summary=[];table=[]
metrics=['gen_bray_curtis','gen_richness_mse','gen_richness_rmse','gen_cov_offdiag','gen_mmd2_clr',
         'gen_cov_offdiag_rel','gen_cov_offdiag_floor','base_zero_cov','base_colperm','base_train_rows']
for cell,label in [('dm','DM'),('dtm','DTM'),('ln_glasso1','LN (GL 1)'),('ltn_glasso1','LTN (GL 1)')]:
    g=df[df.cell==cell] if len(df) else df
    complete=len(g)==3 and g.seed.nunique()==3
    rec=dict(cell=cell,label=label,n_seeds=len(g),complete=complete)
    for key in metrics:
        rec[key+'_mean']=float(g[key].mean()) if complete else np.nan
        rec[key+'_std']=float(g[key].std(ddof=1)) if complete else np.nan
    summary.append(rec)
    table.append(([label],[{k:rec[k+'_mean'] for k in metrics} if complete else None],'models'))
for key,label in [('base_colperm','Permuted columns'),('base_train_rows','Training rows'),('base_zero_cov','Zero covariance')]:
    g=df[df.cell=='dm'] if len(df) else df
    value=float(g[key].mean()) if len(g)==3 else np.nan
    table.append(([label],[dict(gen_cov_offdiag=value)],'references'))
pd.DataFrame(summary).to_csv(DATA/'covariance_nodec_summary.csv',index=False)
status=dict(expected_fits=12,scored_fits=len(records),complete=len(records)==12,
    cohort='LifeLinesDeep_2016',samples=1135,taxa=138,seeds=[0,1,2],decoder='none',
    study_map='none',u_prior='learned diagonal Gaussian',generation_neural_parameters=0,
    encoder='neural, training/inference only',baseline_match_to_original_pilot=True,
    count_depth='observed n_reads',scoring_threads=1)
(DATA/'covariance_nodec_status.json').write_text(json.dumps(status,indent=2)+'\n')
(DATA/'covariance_nodec_provenance.json').write_text(json.dumps(dict(sources=sources),indent=2)+'\n')
matrix('new_covariance_nodec.tex','Covariance calibration without a neural decoder.',
    'LifeLinesDeep; fixed output links, no study map; learned diagonal Gaussian prior; observed depths. References: covariance only.',
    'tab:new-covariance-nodec',['Model'],['LifeLinesDeep'],table,lambda labels:'all',prior_only=True)
print(status,flush=True)

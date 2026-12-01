#!/usr/bin/env python
"""Normalize RCC per-seed covariance summaries using exact real-data norms.

Preserve raw inputs. Ratio of sums is evaluated within each seed before seed
means/intervals are rendered; never substitute the mean of per-study ratios.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import json,csv,ast
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'outputs/thesis_supplements/data'
OUT=DATA/'normalized_F_20261110'
NAMES=['new_results_per_seed','healthy_full_per_seed','full_healthy_factorial_per_seed','hmc_unconditional_per_seed','randtree_nodec_per_seed','covariance_nodec_per_seed','noz_mini_per_seed']

@lru_cache(None)
def direct(run):
 p=ROOT/run/'metrics_cov_per_batch_test.csv'
 if not p.exists():return {}
 with p.open() as f:rows=list(csv.DictReader(f))
 return {mode:float(np.mean([float(r['real_offdiag_norm']) for r in rows if r['mode']==mode])) for mode in ['prior','posterior'] if any(r['mode']==mode for r in rows)}

@lru_cache(None)
def identity(run):
 path=ROOT/run/'holdout_split.json'
 return json.loads(path.read_text())['test_ids_sha1'] if path.exists() else None

def main():
 OUT.mkdir(exist_ok=True)
 frames={name:pd.read_csv(DATA/(name+'.csv')) for name in NAMES}
 runs=sorted({r for df in frames.values() for r in df.run_dir if isinstance(r,str)})
 with ThreadPoolExecutor(12) as pool:denoms=dict(zip(runs,pool.map(direct,runs)))
 registry={}
 coarse={}
 conflicts=set()
 configs={}
 for manifest in (ROOT/"experiments").glob("*runs.tsv"):
  with manifest.open() as f:
   for r in csv.DictReader((l for l in f if not l.startswith("#")),delimiter="\t"):
    if r.get("run_dir") and r.get("config"):configs[r["run_dir"]]=r["config"]
 node=next(n for n in ast.parse((ROOT/"src/treevae/loader.py").read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="BUNDLE_KEYS" for t in n.targets))
 data_keys=ast.literal_eval(node.value)
 @lru_cache(None)
 def data_key(run):
  path=configs.get(run)
  if not path:return None
  cfg=json.loads((ROOT/path).read_text())
  return json.dumps({k:cfg[k] for k in data_keys[cfg.get("loader","cmd")] if k in cfg},sort_keys=True)
 def key(row):
  split=row.get('split_hash')
  if not isinstance(split,str):split=identity(row['run_dir'])
  if split is None:return None
  k=row.get('K')
  # Factorial records explicitly fix the same 137-taxon full healthy bundle.
  if k is None or pd.isna(k):k=137 if 'full_healthy_factorial' in row['run_dir'] else None
  depth=str(row.get('count_depth','100000')).replace('.0','')
  return (split,int(k) if k is not None else None,depth)
 for name,df in frames.items():
  if name=='noz_mini_per_seed':continue
  for row in df.drop_duplicates('run_dir').to_dict('records'):
   ds=denoms[row['run_dir']];c=key(row)
   finger=(c,data_key(row["run_dir"]))
   if ds and c:
    if c in coarse and any(not np.isclose(coarse[c][m],v,rtol=1e-7,atol=1e-12) for m,v in ds.items()):conflicts.add(c)
    coarse[c]=ds
   if ds and finger:
    if finger in registry:
     for mode,value in ds.items():
      assert np.isclose(registry[finger][mode],value,rtol=1e-6,atol=1e-12),(finger,registry[finger],ds)
    else:registry[finger]=ds
 print('Direct denominators:',sum(bool(d) for d in denoms.values()),'of',len(runs),'runs; real-data identities:',len(registry),flush=True)
 missing=[];coverage={}
 for name,df in frames.items():
  df=df.copy();got=0
  for i,row in df.iterrows():
   if name=='noz_mini_per_seed':
    norm=row.base_zero_cov
    for col in ['gen_F','gt_F','gen_F_floor','base_zero_cov','base_colperm','base_train_rows','base_other_study','dec_pu_peps','dec_qu_peps','dec_pu_qeps','dec_qu_qeps']:
     if col in df:df.at[i,col+'_raw']=row[col];df.at[i,col]=row[col]/norm
    pnorm=row.get('pooled_base_zero_cov',np.nan)
    for col in df.columns:
     if col.startswith('pooled_') and not col.endswith(('_rel','_raw')):
      df.at[i,col+'_raw']=row.get(col,np.nan);df.at[i,col]=row.get(col,np.nan)/pnorm
    got+=1;continue
   c=key(row)
   ds=denoms[row.run_dir] or registry.get((c,data_key(row.run_dir)),{}) or (coarse.get(c,{}) if c not in conflicts else {})
   if not ds and name=='covariance_nodec_per_seed':ds={'prior':row.base_zero_cov,'posterior':row.base_zero_cov}
   if not ds:
    missing.append(dict(table_source=name,run_dir=row.run_dir,key=key(row)))
    for col in ['gen_cov_offdiag','gt_cov_offdiag','gen_cov_offdiag_floor']:
     if col in df:df.at[i,col+'_raw']=row[col];df.at[i,col]=np.nan
    continue
   got+=1
   for prefix,mode in [('gen','prior'),('gt','posterior')]:
    if mode not in ds:continue
    norm=ds[mode];df.at[i,prefix+'_F_denominator']=norm
    for col in [prefix+'_cov_offdiag',prefix+'_cov_offdiag_floor']:
     if col in df:
      df.at[i,col+'_raw']=row[col];df.at[i,col]=row[col]/norm
   if name=='covariance_nodec_per_seed':
    for col in ['base_zero_cov','base_colperm','base_train_rows']:
     df.at[i,col+'_raw']=row[col];df.at[i,col]=row[col]/ds['prior']
  coverage[name]={'records':len(df),'normalized':got}
  df.to_csv(OUT/(name+'.csv'),index=False)
  print(name,coverage[name],flush=True)
 (OUT/'coverage.json').write_text(json.dumps(dict(definition='Within seed: sum of off-diagonal Frobenius errors / sum of real off-diagonal covariance norms; seed aggregation follows normalization.',coverage=coverage,missing=missing),indent=2)+'\n')
 print('Missing:',len(missing),flush=True)
if __name__=='__main__':main()

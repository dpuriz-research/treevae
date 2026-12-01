#!/usr/bin/env python
"""Restore reproducible thesis sweeps on RCC, reusing exact checkpoints first."""
import argparse,csv,gc,json,logging,re,subprocess,sys,traceback,os
from pathlib import Path
from collections import OrderedDict
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
import evaluate_paper_metrics as P
import evaluate_cov_frobenius as C
import evaluate_mmd as M
from thesis_scope import exclusion

def atomic(path,data):
 tmp=path.with_suffix('.tmp.'+str(os.getpid()));tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['reuse','fit'],required=True);ap.add_argument('--shard',type=int,required=True);ap.add_argument('--shards',type=int,required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--manifest',default='experiments/thesis_rcc_key_runs.tsv');a=ap.parse_args()
 with (ROOT/a.manifest).open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
 rows=[r for r in rows if (r['reused']=='True')==(a.mode=='reuse')]
 rows=rows[a.shard::a.shards]
 if a.limit:rows=rows[:a.limit]
 torch.set_num_threads(4);P.SKIP_H2=True
 args=SimpleNamespace(require_holdout=True,m_draws=30,cap_per_batch=500,gen_floor=200,min_batch_n=15,mmd_cap=500,max_probe_n=20000,tail_temp=1.,tail_cutoff=.001,skip_probes=True)
 cache=OrderedDict();log=logging.getLogger('restore');logging.basicConfig(level=logging.INFO)
 failures=[]
 for row in rows:
  run=ROOT/row['run_dir']
  reason=exclusion(json.loads((ROOT/row['config']).read_text()),row['tags'])
  if reason:
   print('SCOPE-SKIP',row['run_dir'],reason,flush=True)
   continue
  try:
   if not (run/'best_model.pt').exists():subprocess.run([sys.executable,str(ROOT/'experiments/train_treevae.py'),'--config',row['config']],cwd=str(ROOT),check=True)
   settings=[(1.,.001)]+[(float(m[1]),float(m[2])) for tag in row['tags'].split(',') if (m:=re.fullmatch(r'temp_T([\d.]+)_c([\d.e-]+)',tag)) and float(m[1])!=1.]
   for temp,cutoff in sorted(set(settings)):
    args.tail_temp,args.tail_cutoff=temp,cutoff
    suffix=C.suffix(temp,cutoff)
    paper=run/('metrics_paper_test'+suffix+'.json')
    if not paper.exists():
     d=P.score_run(run,cache,args,log);assert d is not None;atomic(paper,d)
    cov=run/('metrics_cov_test'+suffix+'.json');csvpath=run/('metrics_cov_per_batch_test'+suffix+'.csv')
    if not cov.exists():
     d,rr=C.score_run(run,cache,args,log);atomic(cov,d);pd.DataFrame(rr).to_csv(csvpath,index=False)
    elif 'gen_cov_offdiag_normalized' not in json.loads(cov.read_text()):
     d=json.loads(cov.read_text());d.update(C.summarise(pd.read_csv(csvpath).to_dict('records')));atomic(cov,d)
    mmd=run/('metrics_mmd_test'+suffix+'.json')
    # MMD is no longer part of the requested thesis tables. Existing outputs
    # remain on disk; new workers do not regenerate them.
   print('COMPLETE',row['run_dir'],flush=True)
  except Exception as exc:
   failures.append(dict(run_dir=row['run_dir'],error=str(exc)));traceback.print_exc()
  finally:
   while len(cache)>2:cache.popitem(last=False)
   gc.collect()
 out=ROOT/'outputs/thesis_rcc_restore/_status';out.mkdir(exist_ok=True,parents=True)
 atomic(out/f'{a.mode}_{a.shard}.json',dict(mode=a.mode,shard=a.shard,attempted=len(rows),failures=failures))
 if failures:raise SystemExit(1)
if __name__=='__main__':main()

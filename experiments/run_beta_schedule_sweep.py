#!/usr/bin/env python
"""Train/score one bounded beta case or prior-matched neural DTM reference."""
import argparse,csv,hashlib,json,logging,os,platform,subprocess,sys,time
from collections import OrderedDict
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
import evaluate_cov_frobenius as C
import cov_debiased as CD
from evaluate_paper_metrics import energy_distance,bray_curtis

PROTOCOL='beta_schedule_F_ratio_sums_v1_500_prior'
OUT=ROOT/'outputs/beta_schedules/_scores'

def posterior_F(frame):
 """Unique-pair squared plugin terms -> the ratio of Frobenius sums.

Each ordinary off-diagonal norm is sqrt(2 * unique-pair sum); sqrt(2)
therefore cancels in the ratio, but square roots must precede study sums.
"""
 d=frame.prop_d2_off.to_numpy(float);n=frame.prop_n2_off.to_numpy(float)
 assert np.all(d>=0) and np.all(n>=0) and np.sqrt(n).sum()>0
 return float(np.sqrt(d).sum()/np.sqrt(n).sum())

def atomic(path,data):
 temp=path.with_suffix('.tmp.'+str(os.getpid()))
 temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)

def complete_clr(run,family,cache=None):
 """Score the requested metric and validation split as each fit finishes."""
 from thesis_completion_data import metric
 from score_thesis_completion import validation
 cache=OrderedDict() if cache is None else cache
 for mode in ['prior','posterior']:
  if metric(run,mode) is None:
   result,rows=CD.score(run,mode,1.,.001,'stochastic',family,cache,logging.getLogger('beta_clr'))
   path=run/f'metrics_covd_{mode}.json'
   atomic(path,result);pd.DataFrame(rows).to_csv(path.with_suffix('.csv'),index=False)
 path=run/'metrics_beta_validation.json'
 if not path.exists():atomic(path,validation(run,cache))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--task',type=int,required=True)
 ap.add_argument('--manifest',default='experiments/beta_schedule_sweep_runs.tsv')
 ap.add_argument('--score-root',default='outputs/beta_schedules/_scores');a=ap.parse_args()
 with (ROOT/a.manifest).open() as f:plan=list(csv.DictReader(f,delimiter='\t'))
 row=plan[a.task];seed=int(row['seed']);arm=row['arm'];run=ROOT/row['run_dir']
 score_root=ROOT/a.score_root;score_root.mkdir(exist_ok=True,parents=True)
 if not (run/'best_model.pt').exists():
  subprocess.run([sys.executable,'experiments/train_treevae.py','--config',row['config']],cwd=str(ROOT),check=True)
 weight_hash=hashlib.sha256((run/'best_model.pt').read_bytes()).hexdigest()
 dest=score_root/f'{arm}_s{seed}.json'
 if dest.exists():
  saved=json.loads(dest.read_text())
  if saved.get('checkpoint_sha256')==weight_hash and saved.get('protocol')==PROTOCOL:
   complete_clr(run,row.get('family','ltn'))
   print('Already scored',arm,seed,flush=True);return
 torch.set_num_threads(4);cache=OrderedDict()
 cfg=json.loads((ROOT/row['config']).read_text())
 family=row.get('family','ltn')
 assert cfg['model']=={'ltn':'tree','dtm':'dm_tree'}[family] and not cfg['unconditional_sn']
 assert cfg['beta']==float(row['target'])
 if cfg.get('beta_schedule')=='anneal_down':assert cfg['beta_start']==float(row['start'])
 current_split=json.loads((run/'holdout_split.json').read_text())
 reference=json.loads((ROOT/f'outputs/pseudocount/s{seed}/healthy_ltn_pc0/holdout_split.json').read_text())
 assert current_split['test_ids_sha1']==reference['test_ids_sha1']
 args=argparse.Namespace(tail_temp=1.,tail_cutoff=.001,min_batch_n=15,require_holdout=True)
 # Reuse the previously measured 1000->1 prior scores only if weights predate them.
 old=ROOT/'outputs/thesis_beta_20261110/per_seed.csv'
 reuse=(row['reused_fit']=='True' and row.get('prior','gaussian')=='gaussian' and family=='ltn'
        and int(row['start'])==1000 and int(row['target'])==1
        and old.exists() and (run/'best_model.pt').stat().st_mtime<=old.stat().st_mtime)
 result={}
 if reuse:
  previous=pd.read_csv(old);hit=previous[(previous.arm=='anneal1000')&(previous.seed==seed)]
  assert len(hit)==1 and hit.iloc[0].run_dir==row['run_dir']
  result.update({k:(v.item() if hasattr(v,'item') else v) for k,v in hit.iloc[0].to_dict().items()})
  result['prior_score_reused']=True
 else:
  m,b,batches,_,_,test=C.load_run(run,cache,args,logging.getLogger('beta_sweep'))
  assert len(batches)==36 and b['dataset'].counts.shape[1]==137
  study=[]
  for bid,real,gen in C.prior_draws(m,b,batches,500,test):
   terms=C.cov_terms(real,gen,True)
   study.append(dict(batch=bid,bc=energy_distance(real,gen,bray_curtis,500,np.random.default_rng(7000)),**terms))
  f=pd.DataFrame(study)
  result.update(bc=float(f.bc.mean()),F=float(f.offdiag.sum()/f.real_offdiag_norm.sum()),
                F_ref=float(f.offdiag_floor.sum()/f.real_offdiag_norm.sum()),prior_score_reused=False)
  f.to_csv(score_root/f'{arm}_s{seed}_prior_per_study.csv',index=False)
  if seed==0:
   with torch.inference_mode():m.generate(batch_id=0,n=500,mode='prior',return_counts=True)
   times=[]
   for trial in range(3):
    torch.manual_seed(8000+trial);start=time.perf_counter()
    with torch.inference_mode():m.generate(batch_id=0,n=500,mode='prior',return_counts=True)
    times.append(time.perf_counter()-start)
   result['generation_500_seconds']=float(np.median(times));result['generation_trials']=times
 post=run/'metrics_covd_posterior.json';postcsv=run/'metrics_covd_posterior.csv'
 if not post.exists() or not postcsv.exists():
  po,rr=CD.score(run,'posterior',1.,.001,'stochastic',family,cache,logging.getLogger('beta_post'))
  atomic(post,po);pd.DataFrame(rr).to_csv(postcsv,index=False)
 po=json.loads(post.read_text());assert po['mode']=='posterior' and po['estimator']=='plug-in vs real sample'
 result.update(posterior_bc=float(po['bc_paired']),posterior_F=posterior_F(pd.read_csv(postcsv)))
 hist=pd.read_csv(run/'training_history.csv')
 finish=int(row['terminal_epoch']) if row.get('terminal_epoch') else int(row['hold_epochs'])+int(row['epochs_per_decade'])*int(np.log10(float(row['start'])/float(row['target'])))
 assert hist.epoch.max()>=finish and np.allclose(hist.loc[hist.epoch>=finish,'beta'],float(row['target']))
 result.update(seed=seed,arm=arm,run_dir=row['run_dir'],start=int(row['start']),target=int(row['target']),
   hold_epochs=int(row['hold_epochs']),epochs_per_decade=int(row['epochs_per_decade']),
   prior=row.get('prior','gaussian'),family=family,schedule_arm=row.get('schedule_arm',arm),
   fit_seconds=float(hist.dt.sum()),epochs=len(hist),checkpoint_sha256=weight_hash,
   test_ids_sha1=current_split['test_ids_sha1'],protocol=PROTOCOL,node=platform.node(),threads=4,
   reused_fit=row['reused_fit']=='True',posterior_protocol='10 draws per held-out row, cap 300; seed 7000 + study')
 assert all(np.isfinite(result[k]) for k in ['bc','F','posterior_bc','posterior_F','fit_seconds'])
 atomic(dest,result)
 complete_clr(run,family,cache)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()

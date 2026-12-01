#!/usr/bin/env python
"""CPU fitting-log and prior-generation timing for the retained controls."""
import argparse,json,logging,platform,sys,time
from pathlib import Path
from collections import OrderedDict
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
import evaluate_cov_frobenius as C
from sampling_controls import sampling_control

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',default='outputs/thesis_key_runtime_20261110');ap.add_argument('--section',default='');a=ap.parse_args()
 out=ROOT/a.out;out.mkdir(exist_ok=True)
 torch.set_num_threads(4);cache=OrderedDict();args=argparse.Namespace(tail_temp=1.,tail_cutoff=.001,min_batch_n=15,require_holdout=True)
 plan=[]
 for fam in ['dm','dtm','ltn']:
  for dec in ['neural','nonneural']:
   plan.append(('neural',fam,dec,f'outputs/full_healthy_factorial/s0/healthy_{fam}_studyon_{dec}','stochastic'))
  for mode in ['stochastic','output_mean_counts','direct']:
   plan.append(('sampling',fam,mode,f'outputs/full_healthy_factorial/s0/healthy_{fam}_studyon_neural',mode))
 for arm in ['base','beta10_ladder','beta100_ladder','beta1000_ladder','anneal1000']:
  run='outputs/full_healthy_factorial/s0/healthy_ltn_studyon_neural' if arm=='base' else 'outputs/beta/s0/healthy_ltn_'+arm
  plan.append(('beta','ltn',arm,run,'stochastic'))
 for fam in ['dm','dtm','ln','ltn','pln','plntree']:
  plan.append(('main',fam,'Study-conditioned neural',f'outputs/full_healthy_factorial/s0/healthy_{fam}_studyon_neural','stochastic'))
 if a.section:plan=[p for p in plan if p[0]==a.section]
 records=[]
 for section,fam,arm,run,mode in plan:
  m,b,_,_,cfg,test=C.load_run(ROOT/run,cache,args,logging.getLogger('timing'))
  h=pd.read_csv(ROOT/run/'training_history.csv')
  def draw():
   with torch.inference_mode(),sampling_control(m,fam,mode):m.generate(batch_id=0,n=500,mode='prior',return_counts=True)
  draw();trials=[]
  for i in range(3):
   torch.manual_seed(100+i);t=time.perf_counter();draw();trials.append(time.perf_counter()-t)
  r=dict(section=section,family=fam,arm=arm,run_dir=run,sampling=mode,fit_seconds=float(h.dt.sum()),epochs=len(h),generation_500_seconds=float(np.median(trials)),trials=trials)
  records.append(r);print(json.dumps(r),flush=True)
 pd.DataFrame(records).to_csv(out/'timings.csv',index=False)
 (out/'provenance.json').write_text(json.dumps(dict(node=platform.node(),threads=4,draws=500,trials=3,warmup=1,fitting='historical sum of epoch train+validation times; excludes loading',inference='generation in one study, including multinomial draws except direct mode; excludes loading',records=records),indent=2)+'\n')
if __name__=='__main__':main()

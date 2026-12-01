#!/usr/bin/env python
import argparse,json,logging
from pathlib import Path
from collections import OrderedDict
import numpy as np
import pandas as pd
import torch
import evaluate_cov_frobenius as cov
import evaluate_mmd as mmd
from evaluate_paper_metrics import energy_distance,bray_curtis
from sampling_controls import sampling_control
ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--family',required=True);ap.add_argument('--sampling',action='store_true');args=ap.parse_args()
args.tail_temp,args.tail_cutoff=1.,.001;args.min_batch_n,args.require_holdout=15,True
loaded=cov.load_run(args.run_dir,OrderedDict(),args,logging.getLogger('factorial'));assert loaded
model,bundle,batches,kind,cfg,keep=loaded
assert len(bundle['dataset'])==7433 and int(bundle['K'])==137
assert len(batches)==36
modes=['stochastic','output_mean_counts','direct'] if args.sampling else ['stochastic']
gammas=mmd.bandwidths(bundle,batches,keep)
counts=bundle['dataset'].counts;s=bundle['dataset'].b_n.numpy()
for mode in modes:
 path=args.run_dir/('metrics_factorial_prior_test'+('' if mode=='stochastic' else '_'+mode)+'.json')
 if path.exists():continue
 rows=[]
 with sampling_control(model,args.family,mode):
  for batch in batches:
   idx=np.flatnonzero((s==batch)&keep);real=counts[idx].numpy();real=real/real.sum(1,keepdims=True)
   torch.manual_seed(int(batch));rng=np.random.default_rng(int(batch))
   with torch.no_grad():_,draw=model.generate(batch_id=batch,n=max(len(idx),200),mode='prior',return_counts=True)
   gen=draw.cpu().numpy();gen=gen/gen.sum(1,keepdims=True)
   assert np.isfinite(gen).all()
   c=cov.cov_terms(real,gen,floor=True);g=mmd.batch_terms(real,gen,gammas,500,rng)
   sq=float(((real>0).sum(1).mean()-(gen>0).sum(1).mean())**2)
   rows.append(dict(batch=int(batch),gen_bray_curtis=energy_distance(real,gen,bray_curtis,500,rng),gen_richness_mse=sq,gen_cov_offdiag=c['offdiag'],gen_mmd2_clr=g['mmd2_clr'],gen_mmd2_prop=g['mmd2_prop']))
 frame=pd.DataFrame(rows);result={k:float(frame[k].mean()) for k in frame if k!='batch'};result['gen_richness_rmse']=float(np.sqrt(result['gen_richness_mse']))
 result.update(eval_split='test',generation_mode='prior',sampling_mode=mode,train_seed=cfg['train_seed'],n_eval_rows=int(keep.sum()),K=137,n_batches_scored=36,eval_seed=0,threads=torch.get_num_threads(),gamma_clr=gammas['clr'],gamma_prop=gammas['prop'])
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(path)
 frame.to_csv(path.with_suffix('.csv'),index=False)
 print(path,flush=True)

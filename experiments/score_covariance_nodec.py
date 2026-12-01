#!/usr/bin/env python
"""Prior metrics and identical training-row references on held-out LifeLinesDeep."""
import argparse,json,logging
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
import evaluate_cov_frobenius as cov
import evaluate_mmd as mmd
from evaluate_paper_metrics import energy_distance,bray_curtis
from score_noz_mini import baselines,to_props

ap=argparse.ArgumentParser();ap.add_argument('--run-dir',required=True,type=Path);a=ap.parse_args()
torch.set_num_threads(1)
a.tail_temp,a.tail_cutoff=1.,.01  # temperature one disables tail processing, as in the original pilot
a.min_batch_n,a.require_holdout=15,True
loaded=cov.load_run(a.run_dir,OrderedDict(),a,logging.getLogger('covariance_nodec'));assert loaded
model,bundle,batches,kind,cfg,test=loaded
assert cfg['decoder']=='none' and cfg['unconditional_sn'] and cfg['u_prior']=='learned_gaussian'
assert len(batches)==1 and bundle['n_batches']==1
assert cfg['include_studies']==['LifeLinesDeep_2016']
assert model.no_decoder and isinstance(model.dec,torch.nn.Identity)
assert sum(p.numel() for p in model.dec.parameters())==0
if kind=='dm_flat':assert not hasattr(model,'dec_alpha')
if kind=='dm_tree':assert not hasattr(model,'dec_ab')
if kind=='flat':assert isinstance(model.dec_logits,torch.nn.Identity)
if kind=='tree':assert isinstance(model.dec_psi,torch.nn.Identity)
gamma=mmd.bandwidths(bundle,batches,test)
records=[]
for b,real,gen in cov.prior_draws(model,bundle,batches,200,test):
    c=cov.cov_terms(real,gen,floor=True)
    rng=np.random.default_rng(0)
    mm=mmd.batch_terms(real,gen,gamma,500,rng)
    mse=float(((real>0).sum(1).mean()-(gen>0).sum(1).mean())**2)
    records.append(dict(gen_bray_curtis=energy_distance(real,gen,bray_curtis,500,rng),
        gen_richness_mse=mse,gen_richness_rmse=float(np.sqrt(mse)),gen_cov_offdiag=c['offdiag'],
        gen_cov_offdiag_rel=c['offdiag_rel'],gen_cov_offdiag_floor=c['offdiag_floor'],
        gen_mmd2_clr=mm['mmd2_clr'],gen_mmd2_prop=mm['mmd2_prop'],n_real=c['n_real'],n_gen=c['n_gen']))
result={key:float(np.mean([r[key] for r in records])) for key in records[0]}
counts=bundle['dataset'].counts;s=bundle['dataset'].b_n.numpy()
result.update(baselines(to_props(counts),s,test,batches,np.random.default_rng(0)))
result.update(family=cfg['_covariance_nodec']['family'],cell=cfg['_covariance_nodec']['cell'],
    decoder='none',neural_generation_parameters=0,u_prior=cfg['u_prior'],unconditional=True,
    latent_dim=int(model.latent_dim),K=int(bundle['K']),n_samples=len(counts),n_batches=1,
    train_seed=cfg['train_seed'],eval_seed=0,threads=1,eval_split='test',generation_mode='prior',
    covariance_measure=cov.COV_MEASURE,count_depth=cfg['count_depth'],gamma_clr=gamma['clr'])
assert result['latent_dim']==int(bundle['n_nodes'] if kind in ('dm_tree','tree') else bundle['K'])
assert all(np.isfinite(result[k]) for k in ['gen_cov_offdiag','base_zero_cov','base_colperm','base_train_rows','gen_mmd2_clr'])
path=a.run_dir/'metrics_covariance_nodec.json';tmp=path.with_suffix('.tmp')
tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path)
print(json.dumps(result,indent=2),flush=True)

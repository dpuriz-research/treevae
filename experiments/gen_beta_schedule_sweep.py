#!/usr/bin/env python
"""Bounded anneal-down sweep: pooled healthy study-conditioned LTN only.

Reuses 100->1 and 1000->1; adds six endpoints plus two decay-rate controls,
each over the same five split/training seeds. No architecture/prior changes.
"""
import ast,csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
SCHEDULES=[(100,1,100),(100,10,100),(1000,1,100),(1000,10,100),
           (1000,100,100),(10000,1,100),(10000,10,100),(10000,100,100),
           (10000,1,50),(10000,1,200)]

def main():
 path=ROOT/'configs/treevae/beta_schedules';path.mkdir(exist_ok=True)
 tree=ast.parse((ROOT/'experiments/train_treevae.py').read_text())
 funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['beta_at_epoch','ladder_end']]
 env={'np':np};exec(compile(ast.Module(body=funcs,type_ignores=[]),'existing_beta_schedule','exec'),env)
 rows=[];checks=[]
 for seed in range(5):
  base=json.loads((ROOT/f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_ltn_studyon_neural.json').read_text())
  assert base['model']=='tree' and not base['unconditional_sn'] and base['count_depth']==100000
  for start,end,speed in SCHEDULES:
   arm=f'b{start}_to{end}_h300_d{speed}'
   reused=(start,end,speed) in [(100,1,100),(1000,1,100)]
   if reused:
    run=f'outputs/beta/s{seed}/healthy_ltn_anneal{start}'
    config=f'configs/treevae/beta/s{seed}__healthy_ltn_anneal{start}.json'
    cfg=json.loads((ROOT/config).read_text());assert (ROOT/run/'best_model.pt').exists()
   else:
    run=f'outputs/beta_schedules/s{seed}/healthy_ltn_{arm}'
    config=f'configs/treevae/beta_schedules/s{seed}__healthy_ltn_{arm}.json'
    cfg=dict(base,beta=float(end),beta_schedule='anneal_down',beta_start=float(start),
      beta_hold_epochs=300,beta_ladder_epochs_per_decade=speed,epochs=3000,out_dir=run)
    for k in ['_healthy_factorial','_beta','_comment']:cfg.pop(k,None)
    cfg['_beta_schedule_sweep']=dict(arm=arm,base=f'full_healthy_factorial s{seed} study-on neural LTN',start=start,target=end,hold_epochs=300,epochs_per_decade=speed)
    allowed={'beta','beta_schedule','beta_start','beta_hold_epochs','beta_ladder_epochs_per_decade','epochs','out_dir'}
    assert {k:v for k,v in cfg.items() if not k.startswith('_') and k not in allowed}=={k:v for k,v in base.items() if not k.startswith('_') and k not in allowed}
    dest=ROOT/config;content=json.dumps(cfg,indent=2)+'\n'
    if dest.exists():assert dest.read_text()==content,config
    else:dest.write_text(content)
   finish=env['ladder_end'](cfg)
   beta=np.array([env['beta_at_epoch'](e,cfg) for e in range(1,cfg['epochs']+1)])
   assert finish==300+speed*int(np.log10(start/end))
   assert np.all(beta[:300]==start) and np.all(np.diff(beta)<=0)
   assert np.allclose(beta[finish-1:],end,rtol=0,atol=1e-12)
   assert beta[finish-2]>end and finish+cfg['patience']<cfg['epochs']
   checks.append(dict(arm=arm,seed=seed,target_epoch=finish,monotone=True,terminal_beta=float(beta[-1]),architecture_unchanged=True))
   rows.append(dict(config=config,run_dir=run,arm=arm,seed=seed,start=start,target=end,hold_epochs=300,epochs_per_decade=speed,reused_fit=reused))
 manifest=ROOT/'experiments/beta_schedule_sweep_runs.tsv'
 with manifest.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
 out=ROOT/'outputs/beta_schedules/_audit';out.mkdir(parents=True,exist_ok=True)
 (out/'schedule_validation.json').write_text(json.dumps(dict(scope='pooled healthy-cohort study-conditioned neural LTN only',new_fits=40,reused_fits=10,seeds=list(range(5)),schedule_checks=checks),indent=2)+'\n')
 print('Validated 10 schedules x 5 seeds: 40 new fits, 10 reused fits.')
if __name__=='__main__':main()

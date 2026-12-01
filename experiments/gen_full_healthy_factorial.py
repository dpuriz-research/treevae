#!/usr/bin/env python
"""Full 36-study conditioning × neural-decoder comparison, one prior family."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parent.parent
old=list(csv.DictReader((ROOT/'experiments/healthy_full_comparison.tsv').open(),delimiter='\t'))
family={'dm_flat':'dm','dm_tree':'dtm','flat':'ln','tree':'ltn','pln':'pln','pln_tree':'plntree'}
base={family[json.loads((ROOT/r['config']).read_text())['model']]:r for r in old if r['arm']=='neural_standard' and int(r['seed'])==0}
rows=[];new=[]
for fam in ['dm','dtm','ln','ltn','pln','plntree']:
 for study in ['on','off']:
  for decoder in ['neural','nonneural']:
   if fam=='plntree' and decoder=='nonneural':continue
   for seed in range(5):
    reuse=next((r for r in old if fam=='ltn' and study=='off' and int(r['seed'])==seed and r['arm']==('neural_learned' if decoder=='neural' else 'nonneural_learned')),None)
    if reuse:
     row=dict(reuse);row.update(family=fam,study=study,decoder=decoder,reused='true')
    else:
     cfg=json.loads((ROOT/base[fam]['config']).read_text());cfg.update(unconditional_sn=study=='off',decoder='mlp' if decoder=='neural' else 'none',u_prior='learned_gaussian',free_bits=0.,train_seed=seed,holdout=dict(seed=seed,test_frac=.3))
     cell=f'healthy_{fam}_study{study}_{decoder}';cfg['out_dir']=f'outputs/full_healthy_factorial/s{seed}/{cell}'
     cfg['_healthy_factorial']=dict(family=fam,study=study,decoder=decoder,cohort='healthy_nonnewborn',expected_rows=7433,expected_studies=36,expected_taxa=137)
     path=ROOT/f'configs/treevae/full_healthy_factorial/cmd/s{seed}__{cell}.json';path.parent.mkdir(parents=True,exist_ok=True)
     text=json.dumps(cfg,indent=2)+'\n'
     if path.exists():assert path.read_text()==text,path
     else:path.write_text(text)
     row=dict(run_dir=cfg['out_dir'],bundle=base[fam]['bundle'],config=str(path.relative_to(ROOT)),tags='full_healthy_factorial',seed=seed,source_run_dir=f'outputs/full_healthy_factorial/{cell}',arm=f'{fam}/{study}/{decoder}',family=fam,study=study,decoder=decoder,reused='false');new.append(row)
    rows.append(row)
assert len(rows)==110 and len(new)==100
for name,data in [('full_healthy_factorial_runs.tsv',rows),('full_healthy_factorial_new_runs.tsv',new)]:
 with (ROOT/'experiments'/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(data)
print('110 matched evaluations: 100 new fits, 10 reused LTN fits; PLN-Tree nonneural arms N/A.')

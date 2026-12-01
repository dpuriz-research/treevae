#!/usr/bin/env python
"""LifeLinesDeep covariance calibration without a neural generation map."""
import csv,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
CELLS=['dm','dtm','ln_glasso1','ltn_glasso1']
rows=[]
for seed in range(3):
    for cell in CELLS:
        source=ROOT/f'configs/treevae/noz_mini/s{seed}__lld_noz_{cell}.json'
        cfg=json.loads(source.read_text())
        family=cell.split('_')[0]
        name=f'lld_nodec_{cell}'
        cfg.update(decoder='none',unconditional_sn=True,u_prior='learned_gaussian',
                   free_bits=0.,out_dir=f'outputs/covariance_nodec/s{seed}/{name}')
        cfg['_covariance_nodec']=dict(family=family,cell=cell,reference_config=str(source.relative_to(ROOT)),
            generation='fixed links; no neural output decoder or study map',
            prior='learned diagonal Gaussian',latent_dimension='K or K-1, determined by loader')
        cfg['_comment']='LifeLinesDeep no-neural-decoder calibration; original pilot cohort, depth, split and covariance settings; learned diagonal Gaussian supplies mean/scale.'
        path=ROOT/f'configs/treevae/covariance_nodec/s{seed}__{name}.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        content=json.dumps(cfg,indent=2)+'\n'
        if path.exists():assert path.read_text()==content,path
        else:path.write_text(content)
        rows.append(dict(seed=seed,family=family,cell=cell,config=str(path.relative_to(ROOT)),run_dir=cfg['out_dir']))
with (ROOT/'experiments/covariance_nodec_runs.tsv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
print('12 fits: LifeLinesDeep × DM/DTM/LN(GL1)/LTN(GL1) × seeds 0–2.')

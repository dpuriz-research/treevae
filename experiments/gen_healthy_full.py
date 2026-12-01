#!/usr/bin/env python
"""Matched unconditional neural/nonneural LTN on all 36 healthy studies."""
from pathlib import Path
import csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
from treevae.loader import bundle_signature

def main():
    with (ROOT/'experiments/uncond_runs.tsv').open() as f:
        old=list(csv.DictReader((l for l in f if not l.startswith('#')),delimiter='\t'))
    references=[r for r in old if '/healthy_nonnewborn/' in r['run_dir']]
    assert len(references)==30
    fields=list(old[0]);comparison=[];new=[]
    for r in references:
        q=dict(r);q['arm']='neural_standard';comparison.append(q)
    for seed in range(5):
        ref=next(r for r in references if int(r['seed'])==seed and '_ltn_glasso1_' in r['run_dir'])
        base=json.loads((ROOT/ref['config']).read_text())
        for decoder,arm in [('mlp','neural_learned'),('none','nonneural_learned')]:
            cfg=dict(base,decoder=decoder,u_prior='learned_gaussian',free_bits=0.0)
            cfg['_healthy_full']={'arm':arm,'reference_config':ref['config'],
                'cohort':'healthy_nonnewborn','expected_rows':7433,'expected_studies':36,
                'expected_taxa':137,'effective_latent_dim':136 if decoder=='none' else 16}
            cfg['_comment']='Full 36-study healthy cohort; matched learned-prior LTN, five held-out seeds.'
            stem=f'healthy_nonnewborn_ltn_{arm}'
            cfg['out_dir']=f'outputs/healthy_full/s{seed}/healthy_nonnewborn/{stem}'
            path=ROOT/f'configs/treevae/healthy_full/cmd/s{seed}__{stem}.json'
            path.parent.mkdir(parents=True,exist_ok=True)
            text=json.dumps(cfg,indent=2)+'\n'
            if path.exists():assert path.read_text()==text,'Refusing to change a generated training config'
            else:path.write_text(text)
            bundle=hashlib.sha1(bundle_signature(cfg).encode()).hexdigest()[:10]
            assert bundle==ref['bundle'],'Data signature differs from the existing unconditional reference'
            row=dict(run_dir=cfg['out_dir'],bundle=bundle,config=str(path.relative_to(ROOT)),
                tags='healthy_full',seed=str(seed),source_run_dir=f'outputs/healthy_full/healthy_nonnewborn/{stem}',arm=arm)
            new.append(row);comparison.append(row)
    for name,rows in [('healthy_full_runs.tsv',new),('healthy_full_comparison.tsv',comparison)]:
        with (ROOT/'experiments'/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=fields,delimiter='\t');w.writeheader();w.writerows(rows)
    (ROOT/'configs/treevae/healthy_full/train_configs.txt').write_text(''.join(r['config']+'\n' for r in new))
    print('10 new LTN fits; 30 existing unconditional references; 8 model/prior arms x 5 seeds.')

if __name__=='__main__':main()

#!/usr/bin/env python
"""Eight unconditional HMC decoder/prior arms, five within-study holdout seeds."""
from pathlib import Path
import csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
from treevae.loader import bundle_signature
SPECS=[('dm','dm_uzmhattn'),('dtm','dtm_uzmhattn'),('ln','ln_diag_uzmhattn'),
       ('ltn','ltn_glasso1_uzmhattn'),('pln','pln_diag_uzmhattn'),('plntree','plntree_lowrank_uzmhattn')]

def main():
    rows=[];signatures=set()
    for family,stem in SPECS:
        source=ROOT/f'configs/treevae/sec331_100k/hmc/hmc_qc_{stem}.json'
        base=json.loads(source.read_text())
        arms=[('neural_standard','mlp','standard')]
        if family=='ltn':arms += [('neural_learned','mlp','learned_gaussian'),('nonneural_learned','none','learned_gaussian')]
        for arm,decoder,prior in arms:
            for seed in range(5):
                cfg=dict(base,unconditional_sn=True,decoder=decoder,u_prior=prior,free_bits=0.,
                    holdout=dict(test_frac=.3,seed=seed),train_seed=seed)
                assert cfg['loader']=='hmc' and cfg['count_depth']=='observed'
                cfg['_hmc_uncond']=dict(arm=arm,family=family,template=str(source.relative_to(ROOT)),
                    expected_rows=109443,expected_studies=322,expected_taxa=130,
                    effective_latent_dim=129 if decoder=='none' else 16)
                cfg['_comment']='Unconditional HMC benchmark and matched learned-prior neural/nonneural LTN; native observed depth.'
                cell=f'hmc_qc_{family}_{arm}'
                cfg['out_dir']=f'outputs/hmc_uncond/s{seed}/hmc_qc/{cell}'
                path=ROOT/f'configs/treevae/hmc_uncond/hmc/s{seed}__{cell}.json'
                path.parent.mkdir(parents=True,exist_ok=True)
                text=json.dumps(cfg,indent=2)+'\n'
                if path.exists():assert path.read_text()==text,'Refusing to overwrite a generated training config'
                else:path.write_text(text)
                signature=bundle_signature(cfg);signatures.add(signature)
                rows.append(dict(run_dir=cfg['out_dir'],bundle=hashlib.sha1(signature.encode()).hexdigest()[:10],
                    config=str(path.relative_to(ROOT)),tags='hmc_uncond',seed=str(seed),
                    source_run_dir=f'outputs/hmc_uncond/hmc_qc/{cell}',arm=arm))
    assert len(rows)==40 and len(signatures)==1
    with (ROOT/'experiments/hmc_uncond_runs.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');writer.writeheader();writer.writerows(rows)
    (ROOT/'configs/treevae/hmc_uncond/train_configs.txt').write_text(''.join(r['config']+'\n' for r in rows))
    print('40 HMC fits: six standard-prior neural decoders plus matched learned-prior neural/nonneural LTN; five seeds, observed depth.')

if __name__=='__main__':main()

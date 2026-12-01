"""Replace Table 5/6 annealed rows with existing, matched beta=1 ablations."""
import argparse
from collections import OrderedDict
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
OUT=ROOT/'outputs/beta1_decoder_tables_20261111'


def score(seed):
    import numpy as np
    import pandas as pd
    import torch
    from evaluate_cov_frobenius import load_run
    from section4_beta100to10 import score as metrics
    from pooled_covariance_normalization import pooled_fp
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    records=[]
    archived=pd.read_csv(ROOT/'outputs/thesis_caption_pooled_update_20261111/pooled_decoders_per_study_seed.csv')
    archived=archived[(archived.seed==seed)&(archived.beta==1)]
    for family in ['dtm','ltn']:
        for decoder in ['mlp','none']:
            g=archived[(archived.family==family)&(archived.decoder==decoder)]
            assert len(g)==36 and g.run_dir.nunique()==1
            run=ROOT/g.run_dir.iloc[0]
            assert g.checkpoint_mtime_ns.nunique()==1
            assert int(g.checkpoint_mtime_ns.iloc[0])==(run/'best_model.pt').stat().st_mtime_ns
            ckpt=torch.load(run/'best_model.pt',map_location='cpu',weights_only=False)
            cfg=ckpt['config']
            assert cfg['beta']==1 and cfg.get('decoder','mlp')==decoder
            assert cfg['u_prior']=='learned_gaussian'
            records.append(dict(scope='pooled',family=family,decoder=decoder,seed=seed,beta=1,
                u_prior=cfg['u_prior'],beta_schedule=cfg.get('beta_schedule','linear'),
                beta_scope=cfg.get('beta_scope','joint'),run_dir=str(run.relative_to(ROOT)),
                checkpoint_sha256=hashlib.sha256((run/'best_model.pt').read_bytes()).hexdigest(),
                n_studies=36,bc=float(g.bc.mean()),richness=float(g.richness.mean()),
                F_prop=pooled_fp(g.to_dict('records')),
                source_scores='outputs/thesis_caption_pooled_update_20261111/pooled_decoders_per_study_seed.csv'))
    reference=np.load(ROOT/f'outputs/thesis_completion_20261110/pooled_vs_gibbs_two_studies/LifeLinesDeep_2016_s{seed}_reference.npz')
    args=argparse.Namespace(tail_temp=1.,tail_cutoff=.001,min_batch_n=4,require_holdout=True)
    cache=OrderedDict()
    for family in ['dtm','ltn']:
        for decoder,suffix in [('mlp','mlpdec'),('none','nodec')]:
            config=ROOT/f'configs/treevae/hsingle/cmd/s{seed}__hs_LifeLinesDeep_2016_{family}_{suffix}.json'
            requested=json.loads(config.read_text());run=ROOT/requested['out_dir']
            model,bundle,_,_,cfg,test=load_run(run,cache,args,logging.getLogger('beta1_tables'))
            assert cfg['beta']==1 and cfg.get('decoder','mlp')==decoder
            assert cfg['u_prior']=='learned_gaussian' and cfg['unconditional_sn']
            ids=np.asarray(bundle['metadata'].index).astype(str)
            assert set(reference['sample_ids'].astype(str)).issubset(set(ids[test]))
            assert bundle['dataset'].counts.shape[1]==reference['counts'].shape[1]==137
            torch.manual_seed(7000)
            with torch.inference_mode():generated=model.generate(batch_id=0,n=500,mode='prior',return_counts=True)[1].numpy()
            records.append(dict(scope='single',family=family,decoder=decoder,seed=seed,beta=1,
                u_prior=cfg['u_prior'],beta_schedule=cfg.get('beta_schedule','linear'),
                beta_scope=cfg.get('beta_scope','joint'),run_dir=str(run.relative_to(ROOT)),
                checkpoint_sha256=hashlib.sha256((run/'best_model.pt').read_bytes()).hexdigest(),
                n_test=len(reference['sample_ids']),n_studies=1,
                test_ids_sha1=hashlib.sha1('\n'.join(sorted(reference['sample_ids'].astype(str))).encode()).hexdigest(),
                **metrics(reference['counts'].astype(float),generated)))
    (OUT/f'seed{seed}.json').write_text(json.dumps(records,indent=2)+'\n')
    print('Scored seed',seed,'using eight existing beta=1 checkpoints.',flush=True)


def publish():
    import numpy as np
    import pandas as pd
    from scipy.stats import t
    import torch
    frame=pd.DataFrame([r for s in range(3) for r in json.loads((OUT/f'seed{s}.json').read_text())])
    assert len(frame)==24
    reference_taxa=json.loads((ROOT/'configs/treevae/section4_beta100to10/s0__single_mlp.json').read_text())['taxa_override']
    for directory in frame.run_dir:
        checkpoint=torch.load(ROOT/directory/'best_model.pt',map_location='cpu',weights_only=False)
        assert list(checkpoint['taxa'])==reference_taxa, directory
    frame.to_csv(OUT/'per_seed.csv',index=False)
    assets=ROOT/'overleaf_upload/thesis/thesis_assets'
    before=OUT/'before';before.mkdir(exist_ok=True)
    for scope,name in [('single','single_study_decoders.tex'),('pooled','pooled_decoders.tex')]:
        path=assets/name
        if not (before/name).exists():shutil.copy2(path,before/name)
        text=path.read_text();lines=[]
        for line in text.splitlines():
            if line.startswith(('DTM &','LTN &')):
                parts=line.split(' & ');family=parts[0].lower();decoder='mlp' if parts[1]=='MLP' else 'none'
                g=frame[(frame.scope==scope)&(frame.family==family)&(frame.decoder==decoder)]
                assert len(g)==3 and sorted(g.seed)==[0,1,2]
                values=[]
                for key,digits in [('bc',4),('richness',2),('F_prop',3)]:
                    a=g[key].to_numpy(float)
                    values.append(f'{a.mean():.{digits}f}'+r' $\pm$ '+f'{t.ppf(.975,2)*a.std(ddof=1)/np.sqrt(3):.{digits}f}')
                line=' & '.join([parts[0],parts[1],*values])+r' \\'
            lines.append(line)
        text='\n'.join(lines)+'\n'
        if scope=='single':
            text=text.replace(r'Single-study DTM ($\beta=1$) and LTN ($100\to10$; hold 300 epochs, 100 epochs/decade)',
                r'Single-study DTM and LTN ($\beta=1$, Gaussian prior)')
        else:
            text=text.replace(r'DTM uses $\beta=1$; LTN uses $100\to10$ (hold 300 epochs; 100 epochs/decade).',
                r'DTM and LTN use $\beta=1$ with a Gaussian prior.')
        assert r'100\to10' not in text, name
        path.write_text(text);shutil.copy2(path,ROOT/'thesis/thesis_assets'/name)
    (OUT/'validation.json').write_text(json.dumps(dict(checkpoints=24,all_beta=1,
        no_new_fits=True,prior='learned_gaussian in original ablation checkpoints; displayed as Gaussian prior',
        single_reference='Saved LifeLinesDeep pooled/Gibbs held-out rows and 100k-read counts',
        pooled_covariance='Within-seed ratio of study-error sums to reference-norm sums',
        richness='Retained original table metric: absolute error for one study; equal-study mean absolute error for pooled cohort',
        seeds=[0,1,2]),indent=2)+'\n')
    from u_only_beta import rebuild
    rebuild()
    shutil.copy2(ROOT/'thesis_updated_20261111.zip',ROOT/'thesis_overleaf_compact.zip')
    print('Updated Tables 5 and 6 with beta=1 results; PDF and compact ZIP rebuilt.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['score','publish']);p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    if a.phase=='score':score(a.seed)
    else:publish()

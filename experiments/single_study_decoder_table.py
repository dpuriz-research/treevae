#!/usr/bin/env python
"""Bounded neural/nonneural single-study ablation, with matched LTN schedules."""
import argparse,csv,hashlib,json,logging,subprocess,sys
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import t
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
from thesis_completion_data import OUT,atomic_json
STUDIES=['LifeLinesDeep_2016','AsnicarF_2021']
DATA=OUT/'single_study_decoder_ablation'
MANIFEST=DATA/'runs.json'


def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    selected=list(csv.DictReader((OUT/'selected_single_study_runs.tsv').open(),delimiter='\t'))
    selected={(r['study'],int(r['seed'])):r for r in selected}
    rows=[]
    for study in STUDIES:
        for seed in range(3):
            for family in ['dtm','ltn']:
                for decoder in ['mlp','none']:
                    if family=='dtm':
                        suffix='mlpdec' if decoder=='mlp' else 'nodec'
                        config=f'configs/treevae/hsingle/cmd/s{seed}__hs_{study}_dtm_{suffix}.json'
                        cfg=json.loads((ROOT/config).read_text());run=cfg['out_dir']
                    else:
                        r=selected[study,seed];config=r['config'];run=r['run_dir']
                        if decoder=='none':
                            cfg={k:v for k,v in json.loads((ROOT/config).read_text()).items() if not k.startswith('_')}
                            cfg.update(decoder='none',out_dir=f'outputs/hsingle_annealed_nodec/s{seed}/{study}/ltn_{r["arm"]}')
                            config=f'configs/treevae/hsingle_annealed_nodec/s{seed}__{study}_ltn_{r["arm"]}.json';run=cfg['out_dir']
                            p=ROOT/config;p.parent.mkdir(parents=True,exist_ok=True)
                            content=json.dumps(cfg,indent=2)+'\n'
                            if p.exists():assert p.read_text()==content
                            else:p.write_text(content)
                    rows.append(dict(study=study,seed=seed,family=family,decoder=decoder,config=config,run_dir=run))
    atomic_json(MANIFEST,rows)
    print('24 comparison cases; six missing annealed nonneural LTN fits.')


def train(task):
    rows=[r for r in json.loads(MANIFEST.read_text()) if r['family']=='ltn' and r['decoder']=='none']
    r=rows[task];run=ROOT/r['run_dir']
    if not (run/'best_model.pt').exists():
        subprocess.run([sys.executable,str(ROOT/'experiments/train_treevae.py'),'--config',str(ROOT/r['config'])],cwd=ROOT,check=True)


def publish():
    from evaluate_cov_frobenius import load_run
    from compare_pooled_vae_gibbs import score
    torch.set_num_threads(4);cache=OrderedDict();records=[];references={}
    args=argparse.Namespace(tail_temp=1.,tail_cutoff=.001,min_batch_n=4,require_holdout=True)
    for r in json.loads(MANIFEST.read_text()):
        run=ROOT/r['run_dir'];m,b,_,_,cfg,test=load_run(run,cache,args,logging.getLogger('single_ablation'))
        assert cfg['decoder']==r['decoder'] and cfg['unconditional_sn']
        assert len(np.unique(b['dataset'].b_n.numpy()))==1
        if r['family']=='ltn':
            sel=json.loads((OUT/'beta_selection.json').read_text())
            assert cfg['beta_schedule']==sel['beta_schedule'] and cfg['beta_start']==sel['start'] and cfg['beta']==sel['target']
            assert cfg['beta_hold_epochs']==sel['hold_epochs'] and cfg['beta_ladder_epochs_per_decade']==sel['epochs_per_decade']
        else:assert cfg['beta']==1
        # Reuse the strictly held-out reference from the pooled/Gibbs table.
        # This also excludes pooled validation samples used to select beta.
        reference=np.load(OUT/'pooled_vs_gibbs_two_studies'/f'{r["study"]}_s{r["seed"]}_reference.npz')
        ids=tuple(reference['sample_ids'].astype(str));counts=reference['counts'].astype(float)
        assert set(ids).issubset(set(b['metadata'].index[test].astype(str)))
        key=(r['study'],r['seed'])
        if key not in references:references[key]=(ids,counts,b['taxa'])
        ref=references[key];assert ids==ref[0] and np.array_equal(counts,ref[1]) and b['taxa']==ref[2]
        torch.manual_seed(7000)
        with torch.inference_mode():generated=m.generate(batch_id=0,n=500,mode='prior',return_counts=True)[1].numpy()
        rec=dict(r,n_test=len(ids),n_single_study_test=int(test.sum()),latent_dim=int(m.latent_dim) if hasattr(m,'latent_dim') else None,
            test_ids_sha1=hashlib.sha1('\n'.join(sorted(ids)).encode()).hexdigest(),
            checkpoint_mtime_ns=(run/'best_model.pt').stat().st_mtime_ns,
            **score(counts/counts.sum(1,keepdims=True),generated))
        records.append(rec);print(r['study'],r['seed'],r['family'],r['decoder'],rec['bc'],flush=True)
    frame=pd.DataFrame(records);assert len(frame)==24
    frame.to_csv(DATA/'per_seed.csv',index=False)
    def ci(a,digits=3):
        a=np.asarray(a,float);assert len(a)==3 and np.isfinite(a).all()
        return f'{a.mean():.{digits}f}'+r' $\pm$ '+f'{t.ppf(.975,2)*a.std(ddof=1)/np.sqrt(3):.{digits}f}'
    caption=(r'Single-study prior generation: means $\pm$ 95\% $t$ confidence-interval half-widths across seeds 0--2 on matched held-out samples; 137 taxa, 500 generated samples and 100,000 reads. '
        r'DTM uses $\beta=1$; both LTN decoders use the KL schedule selected on pooled validation data. '
        r'All arms retain neural encoders; latent dimension is 16 (MLP decoder) or 136 (none). '
        r'$F_p$ is the normalized covariance distance on proportions.')
    lines=[r'\begin{table}[!ht]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',r'\caption{'+caption+'}',r'\label{tab:single-study-decoders}',
        r'\resizebox{0.95\textwidth}{!}{%',r'\begin{tabular}{@{}llrrr@{}}',r'\toprule',
        r'Model & Mean decoder & BC & Richness & $F_p$ \\',r'\midrule']
    for study in STUDIES:
        group=frame[frame.study==study]
        lines.append(r'\multicolumn{5}{l}{\textit{'+study.replace('_',r'\_')+r'}} \\')
        for family in ['dtm','ltn']:
            for dec in ['mlp','none']:
                g=group[(group.family==family)&(group.decoder==dec)]
                lines.append(' & '.join([family.upper(),'MLP' if dec=='mlp' else 'None',
                    *[ci(g[k],4 if k=='bc' else 2 if k=='richness' else 3) for k in ['bc','richness','F_prop']]])+r' \\')
        lines.append(r'\midrule')
    lines[-1]=r'\bottomrule';lines += [r'\end{tabular}','}',r'\end{table}']
    asset=ROOT/'overleaf_upload/thesis/thesis_assets/single_study_decoders.tex'
    asset.write_text('\n'.join(lines)+'\n')
    tex=ROOT/'overleaf_upload/thesis/thesis.tex';text=tex.read_text()
    if r'\label{sec:single-study-experiments}' not in text:
        anchor=r'\section{Discussion}'
        text=text.replace(anchor,r'\section{Single-Study Experiments}'+'\n'+r'\label{sec:single-study-experiments}'+'\n'+r'\input{thesis_assets/single_study_decoders.tex}'+'\n'+r'\FloatBarrier'+'\n'+r'\clearpage'+'\n'+anchor)
        tex.write_text(text)
    atomic_json(DATA/'validation.json',dict(cases=24,seeds=[0,1,2],identical_heldout_samples=True,identical_observed_counts=True,
        LTN_schedule_matched=True,neural_encoders_retained=True,new_fits=6))
    from publish_beta_schedule_sweep import build
    build()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','train','publish']);ap.add_argument('--task',type=int);a=ap.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='train':train(a.task)
    else:publish()

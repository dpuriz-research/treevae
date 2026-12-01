#!/usr/bin/env python
"""Publish the author's 100->10 LTN choice in Section 4 and Figure 8 only."""
import argparse
from collections import OrderedDict
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import t

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments')]
from evaluate_cov_frobenius import load_run, cov_terms
from evaluate_paper_metrics import energy_distance
from pooled_covariance_normalization import pooled_fp

OUT = ROOT/'outputs/section4_beta100to10_20261111'
PROJECT = ROOT/'overleaf_upload/thesis'
ASSETS = PROJECT/'thesis_assets'
METRICS = ['bc', 'richness', 'F_prop']


def score(real_counts, generated):
    assert generated.shape == (500, 137) and np.all(generated.sum(1) == 100000)
    real = real_counts / real_counts.sum(1, keepdims=True)
    gen = generated / generated.sum(1, keepdims=True)
    return dict(bc=energy_distance(real, gen, lambda a,b: .5*cdist(a,b,'cityblock'), 500,
                                  np.random.default_rng(7000)),
                richness=abs((real>0).sum(1).mean()-(gen>0).sum(1).mean()),
                F_prop=cov_terms(real,gen,False)['offdiag_rel'])


def collect():
    torch.set_num_threads(4)
    cases = json.loads((OUT/'fits.json').read_text())
    cases += [dict(seed=s,scope='pooled',decoder='mlp',
        run_dir=f'outputs/beta_schedules/s{s}/healthy_ltn_b100_to10_h300_d100') for s in range(3)]
    cache = OrderedDict()
    args = argparse.Namespace(tail_temp=1.,tail_cutoff=.001,min_batch_n=4,require_holdout=True)
    records = []
    for case in cases:
        run = ROOT/case['run_dir']
        ckpt = run/'best_model.pt'
        dest = OUT/f'{case["scope"]}_{case["decoder"]}_s{case["seed"]}.json'
        if not ckpt.exists():
            continue
        if dest.exists() and json.loads(dest.read_text())['checkpoint_mtime_ns'] == ckpt.stat().st_mtime_ns:
            records.extend(json.loads(dest.read_text())['records'])
            continue
        m,b,batches,_,cfg,test = load_run(run,cache,args,logging.getLogger('section4'))
        assert cfg['beta']==10 and cfg['beta_start']==100 and cfg['beta_schedule']=='anneal_down'
        assert cfg['beta_hold_epochs']==300 and cfg['beta_ladder_epochs_per_decade']==100
        assert cfg['decoder']==case['decoder']
        labels = b['dataset'].b_n.numpy()
        ids = np.asarray(b['metadata'].index).astype(str)
        ref = np.load(ROOT/f'outputs/thesis_completion_20261110/pooled_vs_gibbs_two_studies/LifeLinesDeep_2016_s{case["seed"]}_reference.npz')
        matched = np.flatnonzero(np.isin(ids,ref['sample_ids'].astype(str)))
        assert len(matched)==len(ref['sample_ids']) and test[matched].all()
        lookup = dict(zip(ref['sample_ids'].astype(str),ref['counts']))
        reference_counts = np.stack([lookup[i] for i in ids[matched]])
        # Single-study bundles independently resample the same observations to
        # 100k reads. Score all arms against the saved pooled counts, as Table 8
        # did originally, rather than changing the real reference by arm.
        if case['scope']=='pooled':
            assert np.array_equal(b['dataset'].counts[matched].numpy(),reference_counts)
        result = []
        for batch in batches:
            idx = np.flatnonzero(test & (labels==batch)) if case['scope']=='pooled' else matched
            torch.manual_seed(7000)
            with torch.inference_mode():
                gen = m.generate(batch_id=batch,n=500,mode='prior',return_counts=True)[1].numpy()
            counts = (b['dataset'].counts[idx].numpy().astype(float)
                      if case['scope']=='pooled' else reference_counts.astype(float))
            result.append(dict(**case,batch=batch,evaluation=case['scope'],n_test=len(idx),
                               test_ids_sha256=hashlib.sha256('\n'.join(ids[idx]).encode()).hexdigest(),
                               **score(counts,gen)))
            if case['scope']=='pooled' and batch==int(labels[matched[0]]):
                result.append(dict(**case,batch=batch,evaluation='gibbs',n_test=len(matched),
                                   **score(b['dataset'].counts[matched].numpy().astype(float),gen)))
        dest.write_text(json.dumps(dict(checkpoint_mtime_ns=ckpt.stat().st_mtime_ns,records=result),indent=2)+'\n')
        records.extend(result)
        print(case,'scored',flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(OUT/'per_study_seed.csv',index=False)
    return frame


def cells(frame, evaluation, decoder):
    g = frame[(frame.evaluation==evaluation)&(frame.decoder==decoder)]
    expected = 36 if evaluation=='pooled' else 1
    if g.groupby('seed').size().to_dict() != {0:expected,1:expected,2:expected}:
        return ['---']*3
    means = g.groupby('seed')[METRICS].mean()
    if evaluation == 'pooled':
        for seed, group in g.groupby('seed'):
            means.loc[seed, 'F_prop'] = pooled_fp(group.to_dict('records'))
    return [f'{means[k].mean():.{d}f}'+r' $\pm$ '+
            f'{t.ppf(.975,2)*means[k].std(ddof=1)/np.sqrt(3):.{d}f}' for k,d in zip(METRICS,[4,2,3])]


def publish(frame):
    # Retain the author's table layouts and every unaffected DTM/Bayesian cell.
    for filename,scope in [('gibbs_vae_three_studies.tex','gibbs'),('single_study_decoders.tex','single')]:
        s=(OUT/'before'/filename).read_text()
        lines=[]
        for line in s.splitlines():
            if scope=='gibbs' and line.startswith('Pooled LTN &'):
                line=' & '.join(['Pooled LTN',*cells(frame,'gibbs','mlp')])+r' \\'
            elif scope=='single' and line.startswith('LTN &'):
                dec='mlp' if line.split('&')[1].strip()=='MLP' else 'none'
                line=' & '.join(['LTN','MLP' if dec=='mlp' else 'None',*cells(frame,'single',dec)])+r' \\'
            lines.append(line)
        s='\n'.join(lines)+'\n'
        s=s.replace(r'LTN VAE is standard LTN with a constant $\beta=2$',r'LTN VAE uses $\beta:100\to10$ (hold 300 epochs; 100 epochs/decade)')
        s=s.replace(r'LTN uses the $1000\to50$ KL schedule (these fits predate the final selection)',r'LTN uses $\beta:100\to10$ (hold 300 epochs; 100 epochs/decade); dashes await matching fits')
        if scope=='single':
            s=s.replace(r'$F_p$ is the normalized covariance distance on proportions.',
                r'Latent dimensions: 16 (MLP), 136 (None). $F_p$ is the normalized covariance distance on proportions.')
        s=s.replace(r'\resizebox{0.95\textwidth}',r'\resizebox{0.80\textwidth}').replace(r'\resizebox{0.98\textwidth}',r'\resizebox{0.80\textwidth}')
        (ASSETS/filename).write_text(s)
    old = pd.read_csv(ROOT/'outputs/thesis_caption_pooled_update_20261111/pooled_decoders_per_seed.csv')
    old_studies = pd.read_csv(ROOT/'outputs/thesis_caption_pooled_update_20261111/pooled_decoders_per_study_seed.csv')
    old = old.copy()
    for (family, dec, seed), group in old_studies[old_studies.family == 'dtm'].groupby(['family', 'decoder', 'seed']):
        old.loc[(old.family == family) & (old.decoder == dec) & (old.seed == seed), 'F_prop'] = pooled_fp(group.to_dict('records'))
    lines=[r'\begin{table}[!ht]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',
        r'\caption[Pooled models with and without a neural decoder.]{Pooled healthy-cohort prior generation with a neural (MLP) or no mean decoder. BC and richness are equal-weight means over 36 studies; $F_p$ is the ratio of summed covariance errors to summed reference norms within each seed. Entries are mean $\pm$ 95\% CI over seeds 0--2. DTM uses $\beta=1$; LTN uses $100\to10$ (hold 300 epochs; 100 epochs/decade). Latent dimensions: 16 (MLP), 136 (None).}',
        r'\label{tab:pooled-decoders}',r'\resizebox{0.80\textwidth}{!}{%',r'\begin{tabular}{@{}llrrr@{}}',
        r'\toprule',r'Model & Mean decoder & BC & Richness & $F_p$ \\',r'\midrule',
        r'\multicolumn{5}{l}{\textit{Healthy cMD (36 studies)}} \\']
    for family in ['dtm','ltn']:
        for dec in ['mlp','none']:
            if family=='ltn':
                values=cells(frame,'pooled',dec)
            else:
                g=old[(old.family=='dtm')&(old.decoder==dec)]
                values=[f'{g[k].mean():.{d}f}'+r' $\pm$ '+f'{t.ppf(.975,2)*g[k].std(ddof=1)/np.sqrt(3):.{d}f}' for k,d in zip(METRICS,[4,2,3])]
            lines.append(' & '.join([family.upper(),'MLP' if dec=='mlp' else 'None',*values])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}','}',r'\end{table}']
    (ASSETS/'pooled_decoders.tex').write_text('\n'.join(lines)+'\n')
    pending=[r for r in json.loads((OUT/'fits.json').read_text()) if not (ROOT/r['run_dir']/'best_model.pt').exists()]
    (OUT/'status.json').write_text(json.dumps(dict(schedule='100->10',hold_epochs=300,epochs_per_decade=100,
        seeds=[0,1,2],pending_fits=pending,scored_records=len(frame)),indent=2)+'\n')
    for name in ['per_study_seed.csv','status.json']:
        shutil.copy2(OUT/name,ASSETS/'data'/('section4_beta100to10_'+name))
    for name in ['gibbs_vae_three_studies.tex','single_study_decoders.tex','pooled_decoders.tex']:
        shutil.copy2(ASSETS/name,ROOT/'thesis/thesis_assets'/name)


def build():
    directory=OUT/'build';directory.mkdir(exist_ok=True)
    shutil.copy2(PROJECT/'thesis.bbl',directory/'thesis.bbl')
    for i in range(3):
        with (directory/f'pass{i}.stdout').open('w') as f:
            subprocess.run(['/software/texlive-2023/bin/x86_64-linux/pdflatex','-interaction=nonstopmode',
                '-halt-on-error','-output-directory='+str(directory),'thesis.tex'],cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,check=True)
    log=(directory/'thesis.log').read_text()
    assert not any(x in log for x in ['undefined references','undefined citations','LaTeX Error','Overfull','Label(s) may have changed'])
    for folder in [PROJECT,ROOT/'thesis']:
        shutil.copy2(directory/'thesis.pdf',folder/'thesis.pdf')
    with zipfile.ZipFile(ROOT/'thesis_updated_20261111.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(PROJECT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(PROJECT))
        assert z.testzip() is None
    print('PDF and upload ZIP rebuilt',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['publish','build','train']);ap.add_argument('--task',type=int)
    args=ap.parse_args()
    if args.action=='train':
        case=json.loads((OUT/'fits.json').read_text())[args.task]
        torch.set_num_threads(4)
        if not (ROOT/case['run_dir']/'best_model.pt').exists():
            subprocess.run([sys.executable,str(ROOT/'experiments/train_treevae.py'),'--config',str(ROOT/case['config'])],cwd=ROOT,check=True)
    elif args.action=='publish':
        publish(collect())
    else:
        build()

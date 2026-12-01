#!/usr/bin/env python
"""Saved two-chain fitting times and a warmed posterior-predictive benchmark."""
import json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import t
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
from treevae import load_bundle,dtm_bayes as D
from compare_single_study_methods import ltn_generate


def main():
    torch.set_num_threads(4)
    cfg=json.loads((ROOT/'configs/treevae/hsingle/cmd/s0__hs_AsnicarF_2021_ltn_mlpdec.json').read_text())
    bundle=load_bundle(cfg,ROOT)
    left,parent=bundle['left_mask'].numpy(),bundle['parent_mask'].numpy()
    records=[]
    for study in ['LifeLinesDeep_2016','AsnicarF_2021']:
        for family in ['dm','dtm','ltn']:
            for seed in range(3):
                root=ROOT/'outputs'/('ltn_gibbs_three_robust' if family=='ltn' else f'{family}_bayes_single')/f's{seed}'/study
                if family=='ltn':
                    chains=[np.load(root/f'chain{i}.npz') for i in range(2)]
                    assert all(str(c['pg_backend'])=='robust' for c in chains)
                    fit=sum(float(c['seconds']) for c in chains)
                    draws={k:np.concatenate([c[k] for c in chains]).astype(float) for k in ['mu','Omega']}
                    generate=lambda rng:ltn_generate(draws,500,100000,left,parent,rng)
                else:
                    fit=float(json.loads((root/'scores.json').read_text())['seconds_bayes'])
                    chains=np.load(root/'draws.npz')['chains'].astype(float)
                    draws=chains.reshape(-1,*chains.shape[2:])
                    generate=(lambda rng:D.dm_generate(draws,500,100000,rng)) if family=='dm' else (lambda rng:D.generate(draws,500,100000,left,parent,rng))
                generate(np.random.default_rng(7100))
                timings=[]
                for trial in range(3):
                    rng=np.random.default_rng(7200+trial);start=time.perf_counter();counts=generate(rng);timings.append(time.perf_counter()-start)
                    assert counts.shape==(500,137) and np.all(counts.sum(1)==100000)
                records.append(dict(study=study,family=family,seed=seed,fit_seconds_two_chains=fit,
                    generation_seconds=float(np.mean(timings)),generation_trials=timings))
                print(study,family,seed,'fit_s',fit,'generate_s',np.mean(timings),flush=True)
    out=ROOT/'outputs/thesis_completion_20261110/pooled_vs_gibbs_two_studies'
    atomic=out/'sampler_runtime.json';atomic.write_text(json.dumps(records,indent=2)+'\n')
    pd.DataFrame(records).to_csv(out/'sampler_runtime.csv',index=False)
    def ci(a,scale=1):
        a=np.asarray(a,float)*scale;assert len(a)==3
        return f'{a.mean():.2f}'+r' $\pm$ '+f'{t.ppf(.975,2)*a.std(ddof=1)/np.sqrt(3):.2f}'
    frame=pd.DataFrame(records)
    caption=(r'Single-study Bayesian sampler runtime. Means $\pm$ 95\% $t$ confidence-interval half-widths across seeds 0--2. '
        r'Fitting is the recorded sum of two chain elapsed times, including burn-in, excluding loading and scoring; it is not parallel wall time. '
        r'DM/DTM use 6,000 iterations per chain; LTN uses 10,000. '
        r'Generation uses four CPU threads and averages three warmed calls per seed for 500 samples at 100,000 reads. '
        r'LTN timings describe the unconverged runs in Table~\ref{tab:gibbs-vae-three}.')
    lines=[r'\begin{table}[!ht]',r'\centering',r'\footnotesize',r'\setlength{\tabcolsep}{4pt}',
        r'\caption{'+caption+'}',r'\label{tab:gibbs-runtime}',r'\resizebox{0.70\textwidth}{!}{%',
        r'\begin{tabular}{@{}llrr@{}}',r'\toprule',r'Study & Sampler & Fit, two chains (min) & Generate 500 (ms) \\',r'\midrule']
    for (study,family),g in frame.groupby(['study','family'],sort=False):
        lines.append(' & '.join([study.replace('_',r'\_'),family.upper(),ci(g.fit_seconds_two_chains,1/60),ci(g.generation_seconds,1000)])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}','}',r'\end{table}']
    (ROOT/'overleaf_upload/thesis/thesis_assets/gibbs_runtime.tex').write_text('\n'.join(lines)+'\n')
    from publish_beta_schedule_sweep import build
    build()


if __name__=='__main__':main()

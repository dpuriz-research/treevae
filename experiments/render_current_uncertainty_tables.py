#!/usr/bin/env python
"""Use saved replicates for CIs; display only debiased p covariance values."""
import ast,json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from thesis_completion_data import metric
from standardize_thesis_tables import PROJECT,AUDIT,backup,caption,CI,OMISSION
from research_document_policy import cells
ASSETS=PROJECT/'thesis_assets'
ROOT=PROJECT.parent.parent


def ci(values,digits=4,n=5):
    x=np.asarray(values,float)
    if len(x)!=n or not np.isfinite(x).all():return '---'
    hw=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)
    return f'{x.mean():.{digits}f} $\\pm$ {hw:.{digits}f}'


def table(name,body,label,header,rows,cols):
    path=ASSETS/name;backup(path)
    width='0.80' if name=='training_inference_timing.tex' else '0.95'
    lines=[r'\begin{table}[!ht]',r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{3pt}',
        r'\caption{'+body+'}',r'\label{'+label+'}',r'\resizebox{'+width+r'\textwidth}{!}{%',
        r'\begin{tabular}{'+cols+'}',r'\toprule',header+r' \\',r'\midrule']
    lines+=[' & '.join(row)+r' \\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}','}',r'\end{table}']
    path.write_text('\n'.join(lines)+'\n')


def depth():
    d=pd.read_csv(ROOT/'outputs/thesis_supplements/data/normalized_F_20261110/new_results_per_seed.csv')
    d=d[(d.family.isin(['dm','dtm','ltn']))&(d.cohort=='healthy_nonnewborn')&(d.experiment.isin(['depth_hi','depth_lo']))]
    rows=[];coverage=[]
    for family in ['dm','dtm','ltn']:
        for arm,shown in [('N1k','1k'),('N100k','100k'),('N1m','1M')]:
            for cutoff in [0.,.0001,.001]:
                g=d[(d.family==family)&(d.depth_arm==arm)]
                g=g[g.condition=='baseline'] if cutoff==0 else g[(g.tail_temp==0)&np.isclose(g.tail_cutoff,cutoff)]
                if len(g)!=5 or g.seed.nunique()!=5:continue
                values=g.gen_cov_offdiag.to_numpy(float)
                cov=ci(values)
                rows.append([family.upper(),shown,'0' if cutoff==0 else ('$10^{-4}$' if cutoff==.0001 else '$10^{-3}$'),
                    ci(g.gen_bray_curtis),ci(g.gen_richness_rmse,2),cov])
                coverage.append(dict(family=family,depth=arm,cutoff=cutoff,debiased_p_seeds=len(values)))
    body=(r'Fixed-depth and probability-cutoff controls on healthy cMD. '+CI+
        r' Covariance $F_p$ is the normalized Frobenius distance on raw compositions, computed within each seed using the same saved runs as BC and richness.')
    table('new_threshold.tex',body,'tab:new-threshold',
        r'Model & Reads & $c$ & Bray--Curtis & Richness RMSE & Covariance $F_p$',rows,'lllrrr')
    (AUDIT/'depth_covariance_coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')


def runtime():
    d=pd.read_csv(ROOT/'outputs/thesis_baseline_runtime_20261110/timings.csv');rows=[]
    for r in d.itertuples():
        trial=np.asarray(ast.literal_eval(r.trials),float)*1000
        assert len(trial)==3
        generation=ci(trial,2,n=3)
        family='PLN--Tree' if r.family=='plntree' else r.family.upper()
        rows.append([family,str(r.epochs),f'{r.fit_seconds:.1f}',generation])
    body=(r'Runtime by VAE likelihood decoder: pooled healthy cohort, seed 0, four CPU threads. '
        r'Training is measured once per decoder; no training interval is available. Generation reports the mean $\pm$ 95\% $t$ confidence-interval half-width from three warmed calls generating 500 samples. '
        r'Loading and scoring are excluded; training nodes and stopping epochs differ.')
    table('training_inference_timing.tex',body,'tab:training-inference-timing',
        r'Likelihood decoder & Epochs & Training (s) & Generate 500 (ms)',rows,'lrrr')


def single_study():
    path=ASSETS/'single_study_vae_bayes.tex';text=path.read_text()
    d=pd.read_csv(ROOT/'outputs/single_study_methods_20261110/per_study.csv')
    lines=[]
    for line in text.splitlines():
        if re.match(r'^(DM|DTM|LTN)\s*&',line):
            row=cells(re.sub(r'\\\\\s*$','',line));family=row[0].lower()
            g=d[d.family==family]
            for index,is_vae in [(1,True),(2,False)]:
                values=g[g.method.eq('VAE (single study)')==is_vae].bc
                assert len(values)==6
                original=float(re.search(r'-?\d+\.\d+',row[index])[0])
                assert abs(original-values.mean())<.000051,'Current table and per-study source disagree'
                row[index]=ci(values,n=6)
            line=' & '.join(row)+r' \\'
        lines.append(line)
    text='\n'.join(lines)+'\n'
    text=caption(text,[r'Means $\pm$ 95\% $t$ confidence-interval half-widths across the six studies; these intervals describe between-study variability.'])
    path.write_text(text)


if __name__=='__main__':
    depth();runtime();single_study()
    print('Rendered saved-replicate CIs for depth, runtime, and six-study summary tables')

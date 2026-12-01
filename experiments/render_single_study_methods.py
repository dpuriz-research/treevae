#!/usr/bin/env python
"""Render the completed matched single-study comparison."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'overleaf_upload/thesis/thesis_assets'
DATA=ROOT/'outputs/single_study_methods_20261110'
def main():
 d=pd.read_csv(DATA/'per_study.csv');summary=pd.read_csv(DATA/'summary.csv')
 def write(name,caption,label,cols,header,rows):
  s=['\\begin{table}[!ht]','\\centering',r'\small',r'\setlength{\tabcolsep}{4pt}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{'+cols+'}',r'\toprule',header+r' \\',r'\midrule']
  s += [' & '.join(r)+r' \\' for r in rows]
  s += [r'\bottomrule',r'\end{tabular}','}',r'\end{table}']
  (OUT/name).write_text('\n'.join(s)+'\n')
 rows=[]
 for _,r in summary.iterrows():rows.append([r.family.upper(),f'{r.bc_vae_mean:.4f}',f'{r.bc_bayes_mean:.4f}',f'{r.F_vae_mean:.4f}',f'{r.F_bayes_mean:.4f}',f'{int(r.bc_vae_better_studies)}/6',f'{int(r.F_vae_better_studies)}/6'])
 write('single_study_vae_bayes.tex',r'Matched single-study prior generation: VAE versus Bayesian single-population models. Arithmetic means across six studies, seed 0; identical within-study 70/30 splits, 137 taxa and 100,000 reads, 500 generated samples per study. Lower BC and normalized $F$ are better; the last columns count studies favoring the VAE. DM/DTM parameter inference uses Metropolis; LTN uses P\'olya--Gamma block Gibbs (two 5,000-iteration chains). LTN maximum $\widehat R$ exceeds 1.1, so its comparison is provisional. VAE latent mixing also changes model flexibility: this is not solely an inference-algorithm ablation. VAE early stopping also reserves part of its non-test data for validation.','tab:single-study-vae-bayes','lrrrrrr',r'Model & BC VAE & BC Bayes & $F$ VAE & $F$ Bayes & BC wins & $F$ wins',rows)
 rows=[]
 for (study,fam),g in d.groupby(['study','family'],sort=False):
  v=g[g.method=='VAE (single study)'].iloc[0];b=g[g.method!='VAE (single study)'].iloc[0]
  rows.append([study.replace('_',r'\_'),fam.upper(),str(int(v.n_train)),f'{v.bc:.4f} / {b.bc:.4f}',f'{v.F:.4f} / {b.F:.4f}',f'{b.max_rhat:.2f}'])
 write('single_study_vae_bayes_detail.tex',r'Per-study detail for Table~\ref{tab:single-study-vae-bayes}. Paired entries are VAE / Bayesian. $F$ is the plug-in off-diagonal covariance distance on proportions divided by the real held-out covariance norm, exactly as in the methods. The last column is the maximum available between-chain $\widehat R$; large values limit conclusions about the LTN posterior. No multi-seed confidence intervals are inferred from this seed-0 comparison.','tab:single-study-vae-bayes-detail','llrrrr',r'Study & Model & $N_{\rm train}$ & BC: VAE / Bayes & $F$: VAE / Bayes & $\widehat R$',rows)
 print('Rendered comparison and per-study detail tables.')
if __name__=='__main__':main()

#!/usr/bin/env python
"""Render only the requested controls, Gibbs comparison, beta and runtime tables."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import render_overleaf_matrices as R
from render_single_study_methods import main as render_single
from thesis_completion_data import overlay_frame
ROOT=Path(__file__).resolve().parent.parent
ASSETS=ROOT/'overleaf_upload/thesis/thesis_assets'
DATA=ROOT/'outputs/thesis_supplements/data/normalized_F_20261110'
R.MEASURES=[('gen_bray_curtis','gt_bray_curtis',4),('gen_richness_rmse','gt_richness_rmse',2),('gen_clr_rel_off','gt_clr_rel_off',4),('gen_mmd2_clr','gt_mmd2_clr',4)]
R.LEGEND=r'Columns report BC, richness RMSE, scaled CLR covariance error $E_{\mathrm{cov}}$, and CLR-MMD$^2$; lower is better. '
FAMS={'dm':'DM','dtm':'DTM','ltn':'LTN'}
def write(name,caption,label,cols,head,rows):
 s=[r'\begin{table}[!ht]',r'\centering',r'\small',r'\setlength{\tabcolsep}{4pt}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{'+cols+'}',r'\toprule',head+r' \\',r'\midrule']
 s+=[' & '.join(row)+r' \\' for row in rows]
 s += [r'\bottomrule',r'\end{tabular}','}',r'\end{table}']
 (ASSETS/name).write_text('\n'.join(s)+'\n')
def caption_add(name,detail):
 from research_document_policy import caption_spans
 p=ASSETS/name;s=p.read_text();spans=list(caption_spans(s));assert len(spans)==1
 a,b,short,body=spans[0];s=s[:a]+r'\caption['+(short or body)+']{'+body+' '+detail+'}'+s[b:];p.write_text(s)
def main():
 coverage=json.loads((DATA/'coverage.json').read_text());assert not coverage['missing']
 d=overlay_frame(pd.read_csv(DATA/'full_healthy_factorial_per_seed.csv'));rows=[]
 for f,label in FAMS.items():
  for dec,shown in [('neural','Neural'),('nonneural','Nonneural')]:
   g=d[(d.family==f)&(d.study=='on')&(d.decoder==dec)&(d.sampling=='stochastic')]
   rows.append(([label,shown],[R.means(g)],f))
 R.matrix('new_healthy_factorial.tex','Neural versus nonneural decoding on the pooled healthy cohort.','','tab:new-healthy-factorial',['Model','Decoder'],['Healthy'],rows,lambda x:x[0],prior_only=True)
 caption_add('new_healthy_factorial.tex',r'All 36 studies are fitted jointly with study conditioning, the same learned-Gaussian prior family, 100,000 reads and five split/training seeds. Columns report BC, richness RMSE, scaled CLR covariance error $E_{\mathrm{cov}}$ and CLR-MMD$^2$. Nonneural decoding retains a fitting encoder and changes the latent dimension from 16 to 136; this is not a dimension-matched neural-network ablation.')
 n=pd.read_csv(DATA/'new_results_per_seed.csv');single=overlay_frame(n[(n.experiment=='hsingle')&(n.condition=='baseline')&(n.uz=='unconditional')]);rows=[]
 for f,label in FAMS.items():
  for dec,shown in [('neural','Neural'),('decoder-free','Nonneural')]:
   g=single[(single.family==f)&(single.variant==dec)]
   rows.append(([label,shown],[R.study_means(g)],f))
 R.matrix('new_healthy_single.tex','The 36 healthy studies, each fitted alone.','','tab:new-healthy-single',['Model','Decoder'],['Healthy'],rows,lambda x:x[0])
 caption_add('new_healthy_single.tex',r'The same 137 taxa are retained. Each cell averages study-specific normalized metrics over 36 separate one-study models, each a five-seed mean; it is not the pooled-cohort ratio of sums. Columns report BC, richness RMSE, scaled CLR covariance error $E_{\mathrm{cov}}$ and CLR-MMD$^2$, each prior / posterior.')
 rows=[]
 for f,label in FAMS.items():
  for mode,shown in [('stochastic','Stochastic'),('output_mean_counts','Output mean + counts'),('direct','Direct proportions')]:
   g=d[(d.family==f)&(d.study=='on')&(d.decoder=='neural')&(d.sampling==mode)]
   rows.append(([label,shown],[R.means(g)],f))
 R.matrix('new_healthy_sampling.tex','Stochastic versus deterministic output sampling.','','tab:new-healthy-sampling',['Model','Sampling'],['Healthy'],rows,lambda x:x[0],prior_only=True)
 caption_add('new_healthy_sampling.tex',r'The same pooled healthy-cohort checkpoints and latent sampling are retained. Output-mean sampling removes conditional output noise; direct proportions additionally remove the count draw. Columns report BC, richness RMSE, scaled CLR covariance error $E_{\mathrm{cov}}$ and CLR-MMD$^2$, averaged over five seeds. Latent draws remain stochastic.')
 # A compact depth/cutoff control used by the author's sparsity paragraph.
 z=overlay_frame(n[(n.family.isin(FAMS))&(n.cohort=='healthy_nonnewborn')&(n.experiment.isin(['depth_hi','depth_lo']))]);rows=[]
 for f,label in FAMS.items():
  for arm,shown in [('N1k','1k'),('N100k','100k'),('N1m','1M')]:
   for cutoff in [0.,.0001,.001]:
    g=z[(z.family==f)&(z.depth_arm==arm)]
    g=g[g.condition=='baseline'] if cutoff==0 else g[(g.tail_temp==0)&np.isclose(g.tail_cutoff,cutoff)]
    rows.append(([label,shown,R.cutoff_label(cutoff)],[R.means(g)],f))
 R.matrix('new_threshold.tex','Key fixed-depth and probability-cutoff controls.','','tab:new-threshold',['Model','Reads','$c$'],['Healthy'],rows,lambda x:x[0],prior_only=True)
 caption_add('new_threshold.tex',r'Healthy cMD; fixed 1k, 100k and 1M reads with cutoffs 0, $10^{-4}$ and $10^{-3}$. Columns report BC, richness RMSE, scaled CLR covariance error $E_{\mathrm{cov}}$ and CLR-MMD$^2$, averaged over five seeds. Probabilities below the cutoff are removed and survivors renormalized; targets differ across depths. The exhaustive grid is omitted.')
 # Joint VAE versus single-study sampler comparison, keeping each model's own test split.
 joint=json.loads((ROOT/'outputs/compare_ltn_vae_gibbs/results_normalized_F.json').read_text());matched=pd.read_csv(ROOT/'outputs/single_study_methods_20261110/per_study.csv')
 rows=[];flat=[]
 for study,r in joint.items():
  for fam,label in FAMS.items():
   v=r['VAE '+label+' (study-conditioned)']
   b=matched[(matched.study==study)&(matched.family==fam)&(matched.method!='VAE (single study)')].iloc[0]
   rows.append([study.replace('_',r'\_'),label,f'{v["bc"]:.4f} / {b.bc:.4f}',f'{v["F"]:.4f} / {b.F:.4f}',f'{b.max_rhat:.2f}'])
   flat.append(dict(study=study,family=fam,vae_bc=v['bc'],bayes_bc=b.bc,vae_F=v['F'],bayes_F=b.F))
 pd.DataFrame(flat).to_csv(ROOT/'outputs/single_study_methods_20261110/joint_comparison.csv',index=False)
 write('joint_vae_gibbs_comparison.tex',r'Pooled healthy-cohort VAE versus Bayesian models fitted to six individual studies. Entries are study-conditioned pooled VAE / single-study Bayesian, seed 0, 137 taxa, 100,000 reads and 500 draws. Each model is evaluated on its own held-out rows; the joint and separate splits differ, so these are not paired test-sample contrasts. DM/DTM use Metropolis; LTN uses P\'olya--Gamma block Gibbs. The last column gives sampler maximum $\widehat R$; LTN chains have incomplete convergence. $F$ is normalized on proportions as in the methods.','tab:joint-vae-gibbs','llrrr',r'Study & Model & BC VAE / Bayes & $F$ VAE / Bayes & $\widehat R$',rows)
 render_single()
 # Higher-beta results are generated only after all five seeds finish scoring.
 p=ROOT/'outputs/thesis_beta_20261110/per_seed.csv'
 if p.exists():
  from publish_beta_schedule_sweep import collect as collect_beta, render as render_beta
  render_beta(collect_beta())
 baseline=ROOT/'outputs/thesis_baseline_runtime_20261110/timings.csv'
 if baseline.exists():
  t=pd.read_csv(baseline);rows=[]
  for _,r in t.iterrows():
   label={'plntree':'PLN--Tree'}.get(r.family,r.family.upper())
   rows.append([label,str(int(r.epochs)),f'{r.fit_seconds:.1f}',f'{1000*r.generation_500_seconds:.1f}'])
  write('training_inference_timing.tex',r'Baseline VAE training and prior-generation runtime, pooled healthy cohort (36 studies, 137 taxa), study-conditioned neural models, seed 0 and the learned-Gaussian prior family. Training is the sum of recorded training/validation epoch durations, excluding data loading and scoring; fitting nodes and stopping epochs differ. Generation is the median of three warmed calls producing 500 samples on a single CPU node with four threads, excluding loading. Counts have nominal depth 100,000; PLN families model depth. These are measured costs, not matched time-to-convergence estimates.','tab:training-inference-timing','lrrr',r'Likelihood decoder & Epochs & Training (s) & Generate 500 (ms)',rows)
 print('Rendered retained control, sampler and runtime tables; beta complete:',p.exists())
if __name__=='__main__':main()

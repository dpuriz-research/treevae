#!/usr/bin/env python
"""Deck comparison figures: Bray-Curtis next to a covariance panel.

Covariance panels use the debiased off-diagonal covariance error on CLR
coordinates (experiments/cov_debiased.py, metrics_covd_<tag>.json; each taxon
pair counted once; 0 = matches the real covariance, 1 = no better than zero
covariance). The decoder and HMC slides take covariance from refits of the same
held-out configurations (gen_decoder_refit.py). Gaussian MMD^2 is not plotted.
"""
from pathlib import Path
import csv,json,re,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,LogNorm
from build_presentation_figures import ROOT,DATA,FIG,PLOT_DATA,save,blocks,FAMS,LABEL,BLUE,TEAL,ORANGE,GRAY,CUTS,CL
FAMS=['dm','dtm','ln','ltn','pln','plntree'];names=[LABEL[f] for f in FAMS]
COV_TITLE='Prior covariance error ↓\n(0 = real, 1 = zero covariance)'
MEASURE='covd_v1_debiased_unique_pairs'

def heat(ax,z,xt,yt,title,fmt='.3f',unsupported=None,log=False,lim=None,blank=None):
 z=np.asarray(z,dtype=float);valid=z[np.isfinite(z)];lo=valid.min() if len(valid) else 0.;hi=valid.max() if len(valid) else 1.
 if lim is not None and np.all(np.isfinite(lim)):lo,hi=lim
 if lo==hi:hi=lo+1
 norm=LogNorm(lo,hi) if log and lo>0 else Normalize(lo,hi)
 cmap=plt.get_cmap('YlOrRd').copy();cmap.set_bad('white');im=ax.imshow(np.ma.masked_invalid(z),aspect='auto',cmap=cmap,norm=norm)
 ax.set(title=title,xticks=range(len(xt)),xticklabels=xt,yticks=range(len(yt)),yticklabels=yt)
 ax.tick_params(axis='x',labelsize=12);ax.tick_params(axis='y',labelsize=14)
 for i,j in np.ndindex(z.shape):
  label='' if blank and (i,j) in blank else 'N/A' if unsupported and (i,j) in unsupported else '—' if not np.isfinite(z[i,j]) else format(z[i,j],fmt)
  ax.text(j,i,label,ha='center',va='center',fontsize=12,color='white' if np.isfinite(z[i,j]) and norm(z[i,j])>.70 else 'black')
 return im

def covd(run_dir,tag='prior',key='clr_rel_off'):
 """One run's debiased covariance score, or None if not (yet) scored."""
 p=ROOT/run_dir/f'metrics_covd_{tag}.json'
 if not p.exists():return None
 d=json.loads(p.read_text())
 return d.get(key) if d.get('measure')==MEASURE else None

def seed_mean(values,need=5):
 v=[x for x in values if x is not None]
 return float(np.mean(v)) if len(v)>=need and len(v)==len(values) else np.nan

# ── decoder comparison, reconstruction, HMC ─────────────────────────────────
# Bray-Curtis: the held-out thesis table. Covariance: the same normalized error
# as every other slide, from refits of the same held-out configs
# (gen_decoder_refit.py), since the original checkpoints are not on this machine.
LIK=ROOT/'overleaf_upload/thesis/thesis_assets/holdout/sec331_likelihood.tex'
legacy=blocks(LIK,1);keys=['DM','DTM','LN','LTN','PLN','PLN--Tree'];coh=['cMD–4','cMD–10','Disease','Healthy','HMC']
COHORT_IDS=['combined4','combined10','disease_nonnewborn','healthy_nonnewborn','hmc_qc']
refit=list(csv.DictReader((ROOT/'experiments/decoder_refit_runs.tsv').open(),delimiter='\t'))
refit_runs=lambda cohort,f:[r['run_dir'] for r in refit if r['cohort']==cohort and r['family']==f]
refit_cov=lambda cohort,f,tag:seed_mean([covd(r,tag) for r in refit_runs(cohort,f)])
REC_TITLE='Reconstruction covariance error ↓\n(0 = real, 1 = zero covariance)'
fig,axes=plt.subplots(1,2,figsize=(13.2,5.0),layout='constrained');rows=[]
z=np.array([[legacy['bc',(f,)][j][0] for j in range(5)] for f in keys]);im=heat(axes[0],z,coh,names,'Prior Bray–Curtis ↓',log=True);fig.colorbar(im,ax=axes[0],fraction=.035,pad=.02)
zc=np.array([[refit_cov(c,f,'prior') for c in COHORT_IDS] for f in FAMS])
im=heat(axes[1],zc,coh,names,COV_TITLE,fmt='.2f')
if np.isfinite(zc).any():fig.colorbar(im,ax=axes[1],fraction=.035,pad=.02)
for i,f in enumerate(FAMS):
 for j,c in enumerate(coh):rows+=[dict(family=f,cohort=c,metric='bc',value=z[i,j]),dict(family=f,cohort=c,metric='cov_rel_off',value=zc[i,j])]
save(fig,'decoder_joint_comparison',pd.DataFrame(rows))
fig,axes=plt.subplots(1,2,figsize=(12.8,4.9),layout='constrained')
z=np.array([legacy['bc',(f,)][-1] for f in keys]);im=heat(axes[0],z,['Prior','Posterior'],names,'HMC: Bray–Curtis ↓',fmt='.4f');fig.colorbar(im,ax=axes[0],fraction=.035,pad=.02)
zc=np.array([[refit_cov('hmc_qc',f,'prior'),refit_cov('hmc_qc',f,'posterior')] for f in FAMS])
im=heat(axes[1],zc,['Prior','Posterior'],names,'HMC: covariance error ↓\n(0 = real, 1 = zero covariance)',fmt='.2f')
if np.isfinite(zc).any():fig.colorbar(im,ax=axes[1],fraction=.035,pad=.02)
save(fig,'hmc_joint_comparison',pd.DataFrame([dict(family=f,metric=m,side=sd,value=v) for i,f in enumerate(FAMS)
 for m,arr in (('bc',z),('cov_rel_off',zc)) for sd,v in zip(('prior','posterior'),arr[i])]))
fig,axes=plt.subplots(1,2,figsize=(13.2,4.8),layout='constrained');rows=[]
z=np.array([[legacy['bc',(f,)][j][1] for j in range(5)] for f in keys])
im=heat(axes[0],z,coh,names,'Reconstruction Bray–Curtis ↓\n(each sample vs its own reconstructions)',log=True);fig.colorbar(im,ax=axes[0],fraction=.035,pad=.02)
zc=np.array([[refit_cov(c,f,'posterior') for c in COHORT_IDS] for f in FAMS])
im=heat(axes[1],zc,coh,names,REC_TITLE,fmt='.2f')
if np.isfinite(zc).any():fig.colorbar(im,ax=axes[1],fraction=.035,pad=.02)
for i,f in enumerate(FAMS):
 for j,c in enumerate(coh):rows+=[dict(family=f,cohort=c,metric='bc_posterior',value=z[i,j]),dict(family=f,cohort=c,metric='cov_rel_off_posterior',value=zc[i,j])]
save(fig,'decoder_reconstruction',pd.DataFrame(rows))

# ── full healthy factorial and sampling: debiased covariance ─────────────────
df=pd.read_csv(DATA/'full_healthy_factorial_per_seed.csv');design=[('on','neural'),('on','nonneural'),('off','neural'),('off','nonneural')]
plan=list(csv.DictReader((ROOT/'experiments/full_healthy_factorial_runs.tsv').open(),delimiter='\t'))
runs=lambda f,study,dec:[r['run_dir'] for r in plan if r['family']==f and r['study']==study and r['decoder']==dec]
BETA8=[r['run_dir'] for r in csv.DictReader((ROOT/'experiments/beta_runs.tsv').open(),delimiter='\t') if r['beta']=='8']
def fac_bc(run):
 p=ROOT/run/'metrics_factorial_prior_test.json'
 return json.loads(p.read_text())['gen_bray_curtis'] if p.exists() else None
names_b8=names+['LTN, β = 8']
BLANK={(6,1),(6,2),(6,3)}
fig,axes=plt.subplots(1,2,figsize=(13.2,5.8),layout='constrained');rows=[]
xt=['Study on\nNeural on','Study on\nNeural off','Study off\nNeural on','Study off\nNeural off']
z=np.full((7,4),np.nan);zc=np.full((7,4),np.nan)
for i,f in enumerate(FAMS):
 for j,(study,dec) in enumerate(design):
  g=df[(df.family==f)&(df.study==study)&(df.decoder==dec)&(df.sampling=='stochastic')]
  if len(g)==5 and g.complete.all():z[i,j]=g['gen_bray_curtis'].mean()
  if f=='plntree' and dec=='nonneural':continue
  zc[i,j]=seed_mean([covd(r,'posterior','bc_paired') for r in runs(f,study,dec)])
  rows+=[dict(family=f,study=study,decoder=dec,metric='bc',value=z[i,j]),dict(family=f,study=study,decoder=dec,metric='bc_reconstruction',value=zc[i,j])]
z[6,0]=seed_mean([fac_bc(r) for r in BETA8]);zc[6,0]=seed_mean([covd(r,'posterior','bc_paired') for r in BETA8])
rows+=[dict(family='ltn_beta8',study='on',decoder='neural',metric='bc',value=z[6,0]),dict(family='ltn_beta8',study='on',decoder='neural',metric='bc_reconstruction',value=zc[6,0])]
for ax,zz,title,fmt in zip(axes,[z,zc],['Prior Bray–Curtis ↓','Reconstruction Bray–Curtis ↓\n(each sample vs its own reconstructions)'],['.3f','.3f']):
 im=heat(ax,zz,xt,names_b8,title,fmt=fmt,unsupported={(5,1),(5,3)},blank=BLANK)
 ax.axhline(5.5,color='white',lw=3)
 if np.isfinite(zz).any():fig.colorbar(im,ax=ax,fraction=.035,pad=.02)
save(fig,'healthy_factorial_comparison',pd.DataFrame(rows))
# Prior vs posterior covariance error on the same factorial: the gap is prior/posterior mismatch.
fig,axes=plt.subplots(1,2,figsize=(13.2,5.8),layout='constrained');rows=[];both=[]
for tag in ('prior','posterior'):
 zz=np.full((7,4),np.nan)
 for i,f in enumerate(FAMS):
  for j,(study,dec) in enumerate(design):
   if f=='plntree' and dec=='nonneural':continue
   zz[i,j]=seed_mean([covd(r,tag) for r in runs(f,study,dec)])
   rows.append(dict(family=f,study=study,decoder=dec,mode=tag,value=zz[i,j]))
 zz[6,0]=seed_mean([covd(r,'pc_prior' if tag=='prior' else 'posterior') for r in BETA8])
 rows.append(dict(family='ltn_beta8',study='on',decoder='neural',mode=tag,value=zz[6,0]))
 both.append(zz)
allv=np.concatenate([b.ravel() for b in both]);allv=allv[np.isfinite(allv)]
lim=(allv.min(),allv.max()) if len(allv) else None
for ax,zz,title in zip(axes,both,['Generation (prior) covariance error ↓','Reconstruction (posterior) covariance error ↓']):
 im=heat(ax,zz,xt,names_b8,title+'\n(0 = real, 1 = zero covariance)',fmt='.2f',unsupported={(5,1),(5,3)},lim=lim,blank=BLANK)
 ax.axhline(5.5,color='white',lw=3)
fig.colorbar(im,ax=list(axes),fraction=.025,pad=.02)
save(fig,'healthy_prior_posterior_cov',pd.DataFrame(rows))
fig,axes=plt.subplots(1,2,figsize=(12.8,5.0),layout='constrained')
modes=['stochastic','output_mean_counts','direct'];z=np.full((6,3),np.nan);zc=np.full((6,3),np.nan)
for i,f in enumerate(FAMS):
 for j,mode in enumerate(modes):
  g=df[(df.family==f)&(df.study=='on')&(df.decoder=='neural')&(df.sampling==mode)]
  if len(g)==5 and g.complete.all():z[i,j]=g['gen_bray_curtis'].mean()
  zc[i,j]=seed_mean([covd(r,'prior' if mode=='stochastic' else f'prior_{mode}') for r in runs(f,'on','neural')])
for ax,zz,title,fmt in zip(axes,[z,zc],['Prior Bray–Curtis ↓',COV_TITLE],['.3f','.2f']):
 im=heat(ax,zz,['Stochastic','Output\nnoise off','Output/count\nnoise off'],names,title,fmt=fmt)
 if np.isfinite(zz).any():fig.colorbar(im,ax=ax,fraction=.035,pad=.02)
save(fig,'healthy_sampling_comparison',pd.DataFrame([dict(family=f,mode=md,metric=m,value=arr[i,k]) for i,f in enumerate(FAMS) for k,md in enumerate(modes) for m,arr in (('bc',z),('cov_rel_off',zc))]))

# ── LTN prior/posterior gap: KL weight and richer priors (healthy), one table ──
pcplan=list(csv.DictReader((ROOT/'experiments/pseudocount_runs.tsv').open(),delimiter='\t'))
betaplan=list(csv.DictReader((ROOT/'experiments/beta_runs.tsv').open(),delimiter='\t'))
richplan=list(csv.DictReader((ROOT/'experiments/richprior_runs.tsv').open(),delimiter='\t'))
GAP_ROWS=[('DM',runs('dm','on','neural')),('DTM',runs('dtm','on','neural')),
          ('LTN, β = 1',[r['run_dir'] for r in pcplan if r['arm']=='pc0']),
          *[(f'LTN, β = {b}',[r['run_dir'] for r in betaplan if r['beta']==b]) for b in ('2','4','8')],
          ('LTN + mixture prior',[r['run_dir'] for r in richplan if r['set']=='healthy' and r['arm']=='mog10']),
          ('LTN + VampPrior',[r['run_dir'] for r in richplan if r['set']=='healthy' and r['arm']=='vamp']),
          *[(f'LTN, no output residual (L = {L})',[r['run_dir'] for r in csv.DictReader((ROOT/'experiments/detltn_runs.tsv').open(),delimiter='\t') if r['latent']==L])
            for L in ('16','64')]]
GAP_COLS=[('Prior\nBray–Curtis ↓','pc_prior','bc_energy','.3f'),('Richness\nRMSE ↓','pc_prior','richness_rmse','.1f'),
          ('Generation\ncovariance error ↓','pc_prior','clr_rel_off','.2f'),('Reconstruction\nBray–Curtis ↓','posterior','bc_paired','.3f'),
          ('Reconstruction\ncovariance error ↓','posterior','clr_rel_off','.2f')]
zt=np.array([[seed_mean([covd(r,tag,key) for r in rr]) for _,tag,key,_ in GAP_COLS] for _,rr in GAP_ROWS])
fig,ax=plt.subplots(figsize=(12.8,5.8),layout='constrained')
col=np.full_like(zt,np.nan)
for j in range(zt.shape[1]):
 v=zt[:,j][np.isfinite(zt[:,j])]
 if len(v):col[:,j]=(zt[:,j]-v.min())/max(v.max()-v.min(),1e-12)
cmap=plt.get_cmap('YlOrRd').copy();cmap.set_bad('white')
ax.imshow(np.ma.masked_invalid(col),aspect='auto',cmap=cmap,vmin=0,vmax=1)
ax.set(xticks=range(len(GAP_COLS)),xticklabels=[c[0] for c in GAP_COLS],yticks=range(len(GAP_ROWS)),yticklabels=[r[0] for r in GAP_ROWS])
ax.xaxis.tick_top();ax.tick_params(axis='x',labelsize=12,length=0);ax.tick_params(axis='y',labelsize=13,length=0)
for i,j in np.ndindex(zt.shape):
 lab='—' if not np.isfinite(zt[i,j]) else format(zt[i,j],GAP_COLS[j][3])
 ax.text(j,i,lab,ha='center',va='center',fontsize=13,color='white' if np.isfinite(col[i,j]) and col[i,j]>.7 else 'black')
for y in (1.5,5.5,7.5):ax.axhline(y,color='white',lw=3)
save(fig,'ltn_gap_attempts',pd.DataFrame(zt,index=[r[0] for r in GAP_ROWS],columns=[c[0].replace('\n',' ') for c in GAP_COLS]).reset_index())

# ── why LTN's generation fails: swap only where the output residual comes from ─
# diag_ltn_eta_study.py (LTN, u from the prior, residual from each source) and
# diag_ref_gen.py (DM/DTM prior draws), healthy cohort, seeds 0-2, same scoring.
DIAG_ROWS=[('Prior, as trained','ltn','prior'),('Encodings of all studies','ltn','pooled_emp'),
           ("Own study's mean, shared spread",'ltn','study_mean'),("Own study's Gaussian",'ltn','study_gauss'),
           ("Own study's encodings",'ltn','study_emp'),("Own study's encodings, with u",'ltn','study_joint'),
           ('DTM, prior','dtm','prior'),("DTM, own study's u",'dtm','study_u'),('DM, prior','dm','prior'),
           ('PLN-Tree, prior','plntree','prior')]
def diag_frame(model):
 d=ROOT/('outputs/diag_eta_study' if model=='ltn' else 'outputs/diag_ref_gen')
 fs=[(f,None) for s in range(3) for f in (d/f'{model}_s{s}_gen.csv',d/f'{model}_s{s}_gen_extra.csv') if f.exists()]
 # replay arms (diag_ltn_eta_study study_joint, diag_ref_gen study_u) live in joint/
 fs+=[(f,('study_joint' if model=='ltn' else 'study_u')) for s in range(3)
      for f in (d/f'joint/{model}_s{s}_gen_extra.csv',d/f'joint/{model}_s{s}_gen.csv') if f.exists()]
 parts=[]
 for f,keep in fs:
  x=pd.read_csv(f).assign(seed=f.name.split('_')[1])
  parts.append(x if keep is None else x[x['mode']==keep])
 return pd.concat(parts) if parts else None
DF={m:diag_frame(m) for m in ('ltn','dtm','dm','plntree')}
def diag_cell(model,arm):
 d=DF[model]
 if d is None or d[d['mode']==arm]['seed'].nunique()<3:return [np.nan]*4
 per=[[x.bc.mean(),x.d2.sum()/x.n2.sum(),(x.gen_rich-x.real_rich).mean(),x.gen_sib.mean()]
      for _,x in d[d['mode']==arm].groupby('seed')]     # seed means, then their mean
 return list(np.mean(per,axis=0))
REAL_SIB=float(DF['ltn']['real_sib'].mean()) if DF['ltn'] is not None else np.nan
DIAG_COLS=[('Bray–Curtis ↓','.3f'),('Covariance\nerror ↓','.2f'),('Extra taxa\nper sample','+.0f'),(f'Sibling-taxa\ncorrelation (real {REAL_SIB:.2f})','.2f')]
zd=np.array([diag_cell(m,a) for _,m,a in DIAG_ROWS],dtype=float)
gap=np.column_stack([zd[:,0],zd[:,1],np.abs(zd[:,2]),np.abs(zd[:,3]-REAL_SIB)])   # colour = distance from real
fig,ax=plt.subplots(figsize=(12.8,6.3),layout='constrained')
col=np.full_like(gap,np.nan)
for j in range(gap.shape[1]):
 v=gap[:,j][np.isfinite(gap[:,j])]
 if len(v):col[:,j]=(gap[:,j]-v.min())/max(v.max()-v.min(),1e-12)
ax.imshow(np.ma.masked_invalid(col),aspect='auto',cmap=cmap,vmin=0,vmax=1)
ax.set(xticks=range(len(DIAG_COLS)),xticklabels=[c[0] for c in DIAG_COLS],yticks=range(len(DIAG_ROWS)),yticklabels=[r[0] for r in DIAG_ROWS])
ax.xaxis.tick_top();ax.tick_params(axis='x',labelsize=12,length=0);ax.tick_params(axis='y',labelsize=13,length=0)
for i,j in np.ndindex(zd.shape):
 lab='—' if not np.isfinite(zd[i,j]) else format(zd[i,j],DIAG_COLS[j][1])
 ax.text(j,i,lab,ha='center',va='center',fontsize=13,color='white' if np.isfinite(col[i,j]) and col[i,j]>.7 else 'black')
ax.axhline(5.5,color='white',lw=3)
save(fig,'ltn_residual_sources',pd.DataFrame(zd,index=[r[0] for r in DIAG_ROWS],columns=[c[0].replace('\n',' ') for c in DIAG_COLS]).reset_index())
if not np.isfinite(zd).all():print('ltn_residual_sources: some cells missing')

# ── root count and thresholding: main LTN cell, observed-depth policies + fixed roots ──
all_data=pd.read_csv(DATA/'new_results_per_seed.csv',low_memory=False)
MAIN='ltn_glasso1_uzmhattn'
r=all_data[(all_data.family=='ltn')&all_data.run_dir.str.contains(MAIN)]
ROWS=[('Observed','depth_rerun','nreads'),('Observed ÷ 1000','depth_rerun','nreads1k'),('Batch Poisson','depth_rerun','pois_batch'),
      ('Fixed 1M','depth_hi','N1m'),('Fixed 10M','depth_hi','N10m'),('Fixed 50M','depth_hi','N50m'),('Fixed 100M','depth_hi','N100m')]
fig,axes=plt.subplots(1,3,figsize=(16,7.4),layout='constrained')
z=np.full((len(ROWS),6),np.nan);zr=np.full((len(ROWS),6),np.nan);zc=np.full((len(ROWS),6),np.nan);rows=[]
for i,(lab,exp,arm) in enumerate(ROWS):
 rr=r[(r.experiment==exp)&(r.depth_arm==arm)]
 for j,c in enumerate(CUTS):
  g=rr[rr.condition=='baseline'] if c==0 else rr[(rr.tail_temp==0)&np.isclose(rr.tail_cutoff,c,rtol=1e-10,atol=1e-14)]
  if len(g)==20 and g.score_suites_complete.all():
   z[i,j]=g.groupby(['seed','cohort'])['gen_bray_curtis'].mean().groupby('seed').mean().mean()
   zr[i,j]=g.groupby(['seed','cohort'])['gen_richness_rmse'].mean().groupby('seed').mean().mean()
  if len(g)==20:
   g=g.assign(cv=[covd(rd,'prior' if c==0 else f'prior_T0_c{c:g}') for rd in g.run_dir])
   if g.cv.notna().all():zc[i,j]=g.groupby(['seed','cohort']).cv.mean().groupby('seed').mean().mean()
  rows+=[dict(depth=lab,cutoff=c,metric='bc',value=z[i,j]),dict(depth=lab,cutoff=c,metric='richness_rmse',value=zr[i,j]),
         dict(depth=lab,cutoff=c,metric='cov_rel_off',value=zc[i,j])]
for k,(ax,zz,title,fmt) in enumerate(zip(axes,[z,zr,zc],['Prior Bray–Curtis ↓','Prior richness RMSE (taxa) ↓',COV_TITLE],['.3f','.1f','.2f'])):
 im=heat(ax,zz,CL,[x[0] for x in ROWS],title,fmt=fmt)
 for t in ax.texts:t.set_fontsize(12.5)
 if k:ax.set_yticklabels([])
 if np.isfinite(zz).any():fig.colorbar(im,ax=ax,fraction=.04,pad=.02)
 ax.axhline(2.5,color='white',lw=3);ax.set_xlabel('Fixed probability cutoff')
save(fig,'depth_cutoff_joint',pd.DataFrame(rows))

# ── appendix: fixed-depth and cutoff grid, LTN main cell, one scorer ─────────
FIXED=[('1k','depth_lo','N1k'),('100k','depth_lo','N100k'),('1M','depth_hi','N1m'),('10M','depth_hi','N10m'),
       ('50M','depth_hi','N50m'),('100M','depth_hi','N100m')]
FCOH=['combined4','combined10','disease_nonnewborn','healthy_nonnewborn']
def fixed_runs(exp,arm):
 return [f'outputs/{exp}/s{s}/{c}/{c}_ltn_glasso1_uzmhattn_{arm}' for s in range(5) for c in FCOH]
FG=[('Prior Bray–Curtis ↓','bc_energy','.3f'),('Prior richness RMSE (taxa) ↓','richness_rmse','.1f'),(COV_TITLE,'clr_rel_off','.2f')]
fig,axes=plt.subplots(1,3,figsize=(16,6.4),layout='constrained');rows=[]
for k,(ax,(title,key,fmt)) in enumerate(zip(axes,FG)):
 zz=np.full((len(FIXED),len(CUTS)),np.nan)
 for i,(lab,exp,arm) in enumerate(FIXED):
  for j,c in enumerate(CUTS):
   v=[covd(r,'prior' if c==0 else f'prior_T0_c{c:g}',key) for r in fixed_runs(exp,arm)]
   if all(x is not None for x in v):zz[i,j]=float(np.mean(v))
   rows.append(dict(depth=lab,cutoff=c,metric=key,value=zz[i,j]))
 im=heat(ax,zz,CL,[x[0] for x in FIXED],title,fmt=fmt)
 for t in ax.texts:t.set_fontsize(12.5)
 if k:ax.set_yticklabels([])
 if np.isfinite(zz).any():fig.colorbar(im,ax=ax,fraction=.04,pad=.02)
 ax.set_xlabel('Fixed probability cutoff')
save(fig,'fixed_depth_grid',pd.DataFrame(rows))

# ── population illustration: equal taxon marginals, opposite covariance ─────
P=np.array([[.1,.1,.4,.4],[.4,.4,.1,.1]]);Q=np.array([[.1,.4,.4,.1],[.4,.1,.1,.4]])
fig,(ax,explanation)=plt.subplots(1,2,figsize=(12.8,4.6),gridspec_kw={'width_ratios':[1.7,1]},layout='constrained')
ax.scatter(P[:,0],P[:,1],s=170,color=BLUE,label='Population P')
ax.scatter(Q[:,0],Q[:,1],s=170,color=ORANGE,marker='s',label='Population Q')
ax.plot(P[:,0],P[:,1],color=BLUE,lw=1.5,alpha=.5);ax.plot(Q[:,0],Q[:,1],color=ORANGE,lw=1.5,alpha=.5,ls='--')
ax.set(xlabel='Taxon 1 proportion',ylabel='Taxon 2 proportion',xlim=(0,.5),ylim=(0,.5))
ax.legend(frameon=False,loc='upper right');ax.grid(alpha=.15)
explanation.set_axis_off()
explanation.text(.06,.74,'Four taxa; each taxon is 0.1\nor 0.4 half the time in both',ha='left',va='center',fontsize=15)
explanation.text(.06,.50,'Bray–Curtis energy = 0',ha='left',va='center',fontsize=19)
explanation.text(.06,.30,'Covariance error > 0\n(taxa 1–2 move together in P,\nagainst each other in Q)',ha='left',va='center',fontsize=15)
save(fig,'metric_joint_illustration')

# ── LifeLinesDeep decoder-free covariance pilot: debiased, with references ──
cn=list(csv.DictReader((ROOT/'experiments/covariance_nodec_runs.tsv').open(),delimiter='\t'))
cells=[('dm','DM'),('dtm','DTM'),('ln_glasso1','LN (GL 1)'),('ltn_glasso1','LTN (GL 1)')]
labels,values,errors,post,post_err=[],[],[],[],[]
for cell,lab in cells:
 v=[covd(x['run_dir']) for x in cn if x['cell']==cell];ok=all(y is not None for y in v) and len(v)==3
 labels.append(lab);values.append(np.mean(v) if ok else np.nan);errors.append(np.std(v,ddof=1) if ok else np.nan)
 w=[covd(x['run_dir'],'posterior') for x in cn if x['cell']==cell];okw=all(y is not None for y in w) and len(w)==3
 post.append(np.mean(w) if okw else np.nan);post_err.append(np.std(w,ddof=1) if okw else np.nan)
for key,lab in [('ref_shuffled_clr_rel_off','Shuffled training columns'),('ref_train_clr_rel_off','Training rows')]:
 v=[covd(x['run_dir'],key=key) for x in cn if x['cell']=='dm'];ok=all(y is not None for y in v) and len(v)==3
 labels.append(lab);values.append(np.mean(v) if ok else np.nan);errors.append(np.std(v,ddof=1) if ok else np.nan)
nz=lambda a:[x if np.isfinite(x) else 0 for x in a]
upper=max([v+e for v,e in zip(values+post,errors+post_err) if np.isfinite(v) and np.isfinite(e)]+[1.0])*1.18
fig,ax=plt.subplots(figsize=(12.8,4.0),layout='constrained');y=np.arange(6.);h=.38
ax.barh(y[:4]-h/2,nz(values[:4]),h,xerr=nz(errors[:4]),capsize=2,color=BLUE,error_kw={'ecolor':'#555555','lw':1},label='Generation (prior)')
ax.barh(y[:4]+h/2,nz(post),h,xerr=nz(post_err),capsize=2,color=ORANGE,error_kw={'ecolor':'#555555','lw':1},label='Reconstruction (posterior)')
ax.barh(y[4:],nz(values[4:]),.6,color=[GRAY,TEAL])
ax.invert_yaxis();ax.set(yticks=y,yticklabels=labels,xlabel='Off-diagonal covariance error (CLR) ↓',xlim=(0,upper))
ax.axvline(1.0,color='black',ls='--',lw=1,zorder=0);ax.legend(frameon=False,loc='lower right',fontsize=11)
ax.text(.99,1.02,'Bars show the mean ± SD over seeds; the dashed line marks zero covariance.',va='bottom',ha='right',transform=ax.transAxes,fontsize=11)
for yy,v,e in list(zip(y[:4]-h/2,values[:4],errors[:4]))+list(zip(y[:4]+h/2,post,post_err))+list(zip(y[4:],values[4:],errors[4:])):
 if np.isfinite(v):ax.text(v+(e if np.isfinite(e) else 0)+upper*.012,yy,f'{v:.2f}',va='center',fontsize=11,bbox={'facecolor':'white','edgecolor':'none','pad':1})
save(fig,'covariance_calibration',pd.DataFrame(dict(label=labels,prior=values,prior_sd=errors,posterior=post+[np.nan]*2,posterior_sd=post_err+[np.nan]*2)))

import hashlib
p=ROOT/'presentation_assets/data/figure_provenance.json';report=json.loads(p.read_text())
active=re.sub(r'\\iffalse.*?\\fi\b','',(ROOT/'thesis_presentation.tex').read_text(),flags=re.S).split(r'\appendix',1)[0]
has_covariance=bool(re.search(r'\\begin\{frame\}(\[[^\]]*\])?\{Covariance Fidelity\}',active))
axes=['decoder','HMC','conditioning and neural decoder','single-study neural decoder','sampling','root count and threshold']
if has_covariance:axes.insert(1,'nonneural covariance calibration')
report.update(main_slides=active.count(r'\begin{frame}'),main_plot_slides=8+int(has_covariance),main_math_slides=2+int(has_covariance),main_experimental_axes=axes,covariance_frame_temporarily_omitted=not has_covariance,covariance_decoder='none',covariance_measure=MEASURE,mmd_on_slides=False,citation_source='thesis references.bib',title_source='thesis title page',motivation_source='thesis Introduction and Abstract')
paths=[DATA/'new_results_per_seed.csv',DATA/'full_healthy_factorial_per_seed.csv',ROOT/'experiments/covd_runs.tsv',LIK]
report['sources']=[dict(path=str(x.relative_to(ROOT)),sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in paths]
p.write_text(json.dumps(report,indent=2)+'\n')
print('Comparison figures written: Bray-Curtis + covariance (MMD^2 removed).')

#!/usr/bin/env python
"""Data-driven research-deck figures; incomplete five-seed results stay masked."""
from __future__ import annotations
import json,re,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from prepare_overleaf_mse import blocks,PAIR,number

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'outputs/thesis_supplements/data'
OUT=ROOT/'presentation_assets'
FIG=OUT/'figures';PLOT_DATA=OUT/'data'
FAMS=['dm','dtm','ln','ltn','pln','plntree']
LABEL=dict(dm='DM',dtm='DTM',ln='LN',ltn='LTN',pln='PLN',plntree='PLN–Tree')
COHORTS=['combined4','combined10','disease_nonnewborn','healthy_nonnewborn']
CN=['cMD–4','cMD–10','Disease','Healthy']
CUTS=[0.,1e-6,1e-5,1e-4,1e-3,1e-2]
CL=['None',r'$10^{-6}$',r'$10^{-5}$',r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$']
BLUE='#2466A0';ORANGE='#D37637';TEAL='#248A7D';GRAY='#8D969F';INK='#1D2939'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'axes.titlesize':18,
 'axes.labelsize':15,'xtick.labelsize':14,'ytick.labelsize':14,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#C2C8CF','text.color':INK,
 'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'pdf.fonttype':42,
 'savefig.facecolor':'white','figure.facecolor':'white'})
SOURCES=[]


def save(fig,name,table=None):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.1)
    fig.savefig(FIG/(name+'.png'),dpi=150,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)
    if table is not None:table.to_csv(PLOT_DATA/(name+'.csv'),index=False)


def per_seed_mean(group,metric):
    return group.groupby('seed')[metric].mean()


def mean_ci(group,metric):
    s=per_seed_mean(group,metric)
    return s.mean(),2.776445105*s.std(ddof=1)/np.sqrt(5)


def tex_label(s):
    s=s.split(r'\vphantom')[0]
    s=re.sub(r'^\\shortstack\[l\]\{','',s)
    return s.strip()


def legacy_followup(name):
    path=ROOT/'overleaf_upload/thesis/thesis_assets/holdout'/name
    result=[]
    for line in path.read_text().splitlines():
        if not line.startswith(r'\shortstack[l]{'):continue
        cells=line.split(' & ')
        if len(cells)!=5:continue
        family=tex_label(cells[0]);arm=tex_label(cells[1])
        for cohort,cell in zip(['cMD–4','Healthy','HMC'],cells[2:]):
            m=PAIR.search(cell)
            if m:result.append(dict(decoder=family,arm=arm,cohort=cohort,prior_bc=number(m.group(1)),posterior_bc=number(m.group(2))))
    return pd.DataFrame(result)


def eda():
    source=ROOT/'overleaf_upload/thesis/thesis_assets/table_3_1.json'
    x=json.loads(source.read_text());keys=['comb4','comb10','dis_nn','hlth_nn','hmc_qc'];names=CN+['HMC']
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.3),layout='constrained')
    zeros=np.array([x[k]['zero']*100 for k in keys]);rich=np.array([x[k]['richness'] for k in keys])
    for ax,vals,title,ylabel in zip(axes,[zeros,rich],['More than half the entries are zero','Few taxa are detected in each sample'],['Zero entries (%)','Mean detected taxa']):
        ax.bar(names,vals,color=[BLUE]*4+[TEAL],width=.65)
        ax.set(title=title,ylabel=ylabel,ylim=(0,max(vals)*1.22));ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        for i,v in enumerate(vals):ax.text(i,v+max(vals)*.025,f'{v:.1f}',ha='center',fontsize=11)
    save(fig,'eda_sparsity',pd.DataFrame(dict(cohort=names,zero_percent=zeros,mean_richness=rich)))
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.3),layout='constrained')
    a=np.array([x[k]['bc_within'] for k in keys]);b=np.array([x[k]['bc_between'] for k in keys]);y=np.arange(5)
    axes[0].hlines(y,a,b,color='#BBC8D5',lw=3);axes[0].scatter(a,y,label='Within study',color=GRAY,s=65);axes[0].scatter(b,y,label='Between studies',color=BLUE,s=65)
    axes[0].set(yticks=y,yticklabels=names,xlabel='Mean Bray–Curtis distance',title='Samples separate by study');axes[0].invert_yaxis();axes[0].legend(frameon=False,fontsize=10,loc='lower left')
    r=np.array([x[k]['r2'] for k in keys]);axes[1].barh(y,r,color=[BLUE]*4+[TEAL]);axes[1].set(yticks=y,yticklabels=names,xlabel=r'Study-associated PERMANOVA $R^2$',title='The strength varies across cohorts',xlim=(0,.59));axes[1].invert_yaxis()
    for i,v in enumerate(r):axes[1].text(v+.008,i,f'{v:.3f}',va='center',fontsize=11)
    save(fig,'eda_batch',pd.DataFrame(dict(cohort=names,within=a,between=b,study_r2=r)))
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.5),layout='constrained')
    y=np.arange(5)
    for ax,vals,title,label in zip(axes,[zeros,r],['Sparsity','Study association'],['Zero entries (%)',r'PERMANOVA $R^2$']):
        ax.barh(y,vals,color=[BLUE]*4+[TEAL],height=.65)
        ax.set(yticks=y,yticklabels=names,xlabel=label,title=title,xlim=(0,max(vals)*1.16))
        ax.invert_yaxis()
        for i,v in enumerate(vals):ax.text(v+max(vals)*.02,i,f'{v:.1f}' if label.startswith('Zero') else f'{v:.3f}',va='center',fontsize=14)
    save(fig,'eda_overview',pd.DataFrame(dict(cohort=names,zero_percent=zeros,study_r2=r)))


def legacy():
    folder=ROOT/'overleaf_upload/thesis/thesis_assets/holdout'
    data=blocks(folder/'sec331_likelihood.tex',1);rows=[]
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.7),sharey=True,layout='constrained')
    for ax,(flat,tree) in zip(axes,[('DM','DTM'),('LN','LTN'),('PLN','PLN--Tree')]):
        f=np.array([v[0] if v else np.nan for v in data['bc',(flat,)]]);t=np.array([v[0] if v else np.nan for v in data['bc',(tree,)]]);y=np.arange(5)
        ax.hlines(y,np.minimum(f,t),np.maximum(f,t),color='#B5C9DD',lw=3);ax.scatter(f,y,color=GRAY,s=65,label='Flat decoder');ax.scatter(t,y,color=BLUE,s=65,label='Tree decoder')
        ax.set(xscale='log',xlabel='Prior Bray–Curtis energy ↓',title=flat+' → '+tree.replace('--','–'),yticks=y,yticklabels=CN+['HMC']);ax.grid(axis='x',alpha=.15);
        if not np.isfinite(f[-1]):ax.text(.5,4,'—',transform=ax.get_yaxis_transform(),ha='center',va='center')
        rows += [dict(cohort=c,flat=flat,tree=tree,flat_bc=float(a),tree_bc=float(b)) for c,a,b in zip(CN+['HMC'],f,t)]
    axes[0].invert_yaxis();axes[0].legend(frameon=False,fontsize=10,loc='lower right');save(fig,'decoder_pairs',pd.DataFrame(rows))
    cov=blocks(folder/'sec331_covariance_grid.tex',2);maps=blocks(folder/'sec331_conditioner_grid.tex',2)
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.8),layout='constrained')
    for ax,fam in zip(axes,['LN','LTN']):
        variants=[k[1] for metric,k in cov if metric=='bc' and k[0]==fam]
        matrix=np.array([[cell[0] if cell else np.nan for cell in cov['bc',(fam,v)]] for v in variants]);base=matrix[variants.index('diagonal')]
        ratio=np.log2(matrix/base)
        im=ax.imshow(ratio,cmap='RdBu_r',norm=TwoSlopeNorm(0,vmin=-.6,vmax=.6),aspect='auto')
        ax.set(yticks=np.arange(len(variants)),yticklabels=['Diagonal','Rank 8','Full','GL 1','GL 10','GL 100'],xticks=np.arange(5),xticklabels=CN+['HMC'],title=fam+' decoder');ax.tick_params(axis='x',rotation=30)
        for i in range(len(variants)):
            for j in range(5):ax.text(j,i,'—' if not np.isfinite(matrix[i,j]) else f'{matrix[i,j]/base[j]:.2f}',ha='center',va='center',fontsize=12,color='white' if abs(ratio[i,j])>.40 else INK)
    fig.colorbar(im,ax=axes,shrink=.8,label=r'$log_2$(prior BC / diagonal reference)');save(fig,'covariance_sweep')
    records=[]
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.8),layout='constrained')
    for ax,fam in zip(axes,['LN','LTN']):
        variants=[k[1] for metric,k in maps if metric=='bc' and k[0]==fam]
        matrix=np.array([[cell[0] if cell else np.nan for cell in maps['bc',(fam,v)]] for v in variants]);base=matrix[variants.index('linear')]
        ratio=matrix/base
        im=ax.imshow(np.log2(ratio),cmap='RdBu_r',norm=TwoSlopeNorm(0,vmin=-.6,vmax=.6),aspect='auto')
        ax.set(title=fam,yticks=np.arange(6),yticklabels=['Linear','FiLM','MLP','Single attention','MrVI attention','Multi-head attention'],xticks=np.arange(5),xticklabels=CN+['HMC'])
        ax.tick_params(axis='x',rotation=25)
        for i,j in np.ndindex(ratio.shape):
            ax.text(j,i,'—' if not np.isfinite(ratio[i,j]) else f'{ratio[i,j]:.2f}',ha='center',va='center',fontsize=12,color='white' if abs(np.log2(ratio[i,j]))>.40 else INK)
            records.append(dict(decoder=fam,map=variants[i],cohort=(CN+['HMC'])[j],prior_bc=matrix[i,j],ratio_to_linear=ratio[i,j]))
    fig.colorbar(im,ax=axes,shrink=.8,label='log₂(BC / linear map)')
    save(fig,'study_maps',pd.DataFrame(records))
    records=[];current_metric=None
    for line in (folder/'sec331_hetero_status.tex').read_text().splitlines():
        if r'\textit{Bray--Curtis}' in line:current_metric='bc'
        elif r'\textit{Richness' in line:current_metric=None
        if current_metric=='bc' and line.startswith(('LN &','LTN &')):
            cells=line.split(' & ')
            for cohort,cell in zip(['cMD–4','Healthy','HMC'],cells[3:]):
                match=PAIR.search(cell)
                if match:records.append(dict(decoder=cells[0],structure=cells[1],form='constant' if cells[2]=='constant' else 'sample dependent',cohort=cohort,prior_bc=number(match[1])))
    hd=pd.DataFrame(records);hd.to_csv(PLOT_DATA/'heteroscedastic_per_cohort.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.2),layout='constrained')
    ratio_records=[]
    for ax,fam in zip(axes,['LN','LTN']):
        structures=list(hd[hd.decoder==fam].structure.drop_duplicates());ratios=np.full((3,3),np.nan)
        for i,structure in enumerate(structures):
            for j,cohort in enumerate(['cMD–4','Healthy','HMC']):
                pair=hd[(hd.decoder==fam)&(hd.structure==structure)&(hd.cohort==cohort)].set_index('form').prior_bc
                if len(pair)==2:ratios[i,j]=pair['sample dependent']/pair['constant']
                ratio_records.append(dict(decoder=fam,structure=structure,cohort=cohort,ratio=ratios[i,j]))
        im=ax.imshow(np.log2(ratios),cmap='RdBu_r',norm=TwoSlopeNorm(0,vmin=-2.5,vmax=2.5),aspect='auto')
        ax.set(title=fam,yticks=np.arange(3),yticklabels=['Diagonal','Rank 8','Full'],xticks=np.arange(3),xticklabels=['cMD–4','Healthy','HMC'])
        for i,j in np.ndindex(ratios.shape):ax.text(j,i,'—' if not np.isfinite(ratios[i,j]) else f'{ratios[i,j]:.2f}',ha='center',va='center',fontsize=17,color='white' if abs(np.log2(ratios[i,j]))>1.65 else INK)
    fig.colorbar(im,ax=axes,shrink=.8,label='log₂(BC: sample-dependent / constant)')
    save(fig,'heteroscedastic',pd.DataFrame(ratio_records))
    panels=[]
    for filename,reference,chosen in [
        ('sec331_loss_status.tex','plain ELBO',[r'$\lambda_z=0.1$',r'$\lambda_z=1$',r'$\lambda_z=10$',r'$\beta$ constant',r'$\beta$ sigmoid',r'$\beta$ cyclical']),
        ('sec331_prior_status.tex','standard normal',['learned Gaussian','mixture ($K=10$)','VampPrior ($K=100$)']),
        ('sec331_amort_status.tex','deterministic control',['MLP-direct',r'$u\!\to\!z$ conditioner'])]:
        d=legacy_followup(filename);families=['DM','DTM','LN','LTN','PLN','PLN--Tree'];z=np.full((6,len(chosen)),np.nan)
        for i,fam in enumerate(families):
            ref=d[(d.decoder==fam)&(d.arm==reference)].set_index('cohort').prior_bc
            for j,arm in enumerate(chosen):
                alt=d[(d.decoder==fam)&(d.arm==arm)].set_index('cohort').prior_bc
                pair=pd.concat([ref,alt],axis=1).dropna()
                if len(pair):z[i,j]=np.log2(pair.iloc[:,1]/pair.iloc[:,0]).mean()
        panels.append((z,chosen))
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.8),layout='constrained')
    for ax,(z,labels),title in zip(axes,panels,['Residual penalty','Prior','Stochastic study effect']):
        im=ax.imshow(z,cmap='RdBu_r',norm=TwoSlopeNorm(0,vmin=-1,vmax=1),aspect='auto');ax.set(yticks=np.arange(6),yticklabels=['DM','DTM','LN','LTN','PLN','PLN–Tree'],xticks=np.arange(z.shape[1]),xticklabels=labels,title=title);ax.tick_params(axis='x',rotation=25)
        for i,j in np.ndindex(z.shape):
            if np.isfinite(z[i,j]):ax.text(j,i,f'{2**z[i,j]:.2f}',ha='center',va='center',fontsize=10)
    fig.colorbar(im,ax=axes,shrink=.8,label=r'$log_2$(prior BC / matched reference)');save(fig,'other_sweeps')
    for (z,chosen),name,labels in zip(panels,['loss_sweep','prior_sweep','stochastic_map'],
            [[r'$\lambda_z=.1$',r'$\lambda_z=1$',r'$\lambda_z=10$','Constant β','Sigmoid β','Cyclical β'],
             ['Learned Gaussian','Mixture (K=10)','VampPrior (K=100)'],['Direct inference','u → z inference']]):
        fig,ax=plt.subplots(figsize=(11.6,4.3),layout='constrained')
        im=ax.imshow(z,cmap='RdBu_r',norm=TwoSlopeNorm(0,vmin=-1,vmax=1),aspect='auto')
        ax.set(yticks=np.arange(6),yticklabels=['DM','DTM','LN','LTN','PLN','PLN–Tree'],xticks=np.arange(len(labels)),xticklabels=labels)
        for i,j in np.ndindex(z.shape):
            if np.isfinite(z[i,j]):ax.text(j,i,f'{2**z[i,j]:.2f}',ha='center',va='center',fontsize=17,color='white' if abs(z[i,j])>.65 else INK)
        fig.colorbar(im,ax=ax,shrink=.8,label='log₂(prior BC / reference)')
        rows=[dict(decoder=fam,arm=chosen[j],ratio=2**z[i,j]) for i,fam in enumerate(families) for j in range(len(chosen))]
        save(fig,name,pd.DataFrame(rows))


def hmc_existing():
    path=ROOT/'overleaf_upload/thesis/thesis_assets/holdout/sec331_likelihood.tex'
    data=blocks(path,1);families=['DM','DTM','LN','LTN','PLN','PLN--Tree'];rows=[]
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.5),layout='constrained')
    for j,(ax,title) in enumerate(zip(axes,['Prior Bray–Curtis ↓','Posterior Bray–Curtis ↓'])):
        vals=[data['bc',(fam,)][-1][j] for fam in families]
        ax.barh(np.arange(6),vals,color=[GRAY,BLUE,GRAY,BLUE,GRAY,BLUE],height=.60)
        ax.set(yticks=np.arange(6),yticklabels=[f.replace('--','–') for f in families],xlabel='Five-seed held-out mean',title=title,xlim=(0,max(vals)*1.22))
        ax.invert_yaxis();ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        for i,v in enumerate(vals):
            ax.text(v+max(vals)*.025,i,f'{v:.4f}',va='center',fontsize=14)
            rows.append(dict(family=families[i],mode='prior' if j==0 else 'posterior',bray_curtis=v,source='existing held-out snapshot',new_unconditional_fit=False))
    save(fig,'hmc_existing_decoders',pd.DataFrame(rows))


def controls(df):
    base=df[df.condition=='baseline'];rows=[]
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    un=base[base.experiment=='uncond'];pairs=[('dm','dtm'),('ln','ltn'),('pln','plntree')]
    for i,(flat,tree) in enumerate(pairs):
        a=un[un.family==flat].groupby('seed').gen_bray_curtis.mean();b=un[un.family==tree].groupby('seed').gen_bray_curtis.mean()
        axes[0].plot([a.mean(),b.mean()],[i,i],color='#C4CFDB',lw=3);axes[0].scatter(a.mean(),i,color=GRAY,s=75);axes[0].scatter(b.mean(),i,color=BLUE,s=75)
    axes[0].set(yticks=np.arange(3),yticklabels=['DM → DTM','LN → LTN','PLN → PLN–Tree'],xlabel='Prior BC, mean over four cohorts ↓',title='Tree advantage without study conditioning');axes[0].invert_yaxis()
    r=base[base.experiment=='randtree'];a=r[r.variant=='random'].merge(r[r.variant=='phylo'],on=['cohort','seed'],suffixes=('_r','_p'))
    for i,cohort in enumerate(COHORTS):
        g=a[a.cohort==cohort]
        for offset,metric,color in [(-.09,'gen_bray_curtis',BLUE),(.09,'gen_mmd2_clr',ORANGE)]:
            delta=g[metric+'_r']-g[metric+'_p'];axes[1].errorbar(delta.mean(),i+offset,xerr=2.776445105*delta.std(ddof=1)/np.sqrt(5),fmt='o',color=color,capsize=3)
    axes[1].axvline(0,color=GRAY,lw=1);axes[1].set(yticks=np.arange(4),yticklabels=CN,xlabel='Random − phylogenetic (positive favors phylogeny)',title='Tip labels have selective benefits');axes[1].invert_yaxis()
    axes[1].plot([],[],'o',color=BLUE,label='Bray–Curtis');axes[1].plot([],[],'o',color=ORANGE,label='CLR-MMD²');axes[1].legend(frameon=False,fontsize=10)
    save(fig,'tree_controls')
    fig,ax=plt.subplots(figsize=(12.8,4.1),layout='constrained');rows=[]
    for i,cohort in enumerate(COHORTS):
        g=a[a.cohort==cohort]
        for offset,metric,color in [(-.10,'gen_bray_curtis',BLUE),(.10,'gen_mmd2_clr',ORANGE)]:
            delta=g[metric+'_r']-g[metric+'_p'];ci=2.776445105*delta.std(ddof=1)/np.sqrt(5)
            ax.errorbar(delta.mean(),i+offset,xerr=ci,fmt='o',color=color,capsize=4,ms=8)
            rows.append(dict(cohort=cohort,metric=metric,mean_difference=delta.mean(),ci95_halfwidth=ci,n_pairs=5))
    ax.axvline(0,color=GRAY,lw=1);ax.set(yticks=np.arange(4),yticklabels=CN,xlabel='Shuffled − phylogenetic error (positive favors phylogeny)');ax.invert_yaxis()
    ax.plot([],[],'o',color=BLUE,label='Prior Bray–Curtis');ax.plot([],[],'o',color=ORANGE,label='Prior CLR-MMD²');ax.legend(frameon=False,loc='lower right');ax.grid(axis='x',alpha=.15)
    save(fig,'tree_labels',pd.DataFrame(rows))
    # Full 36-study healthy cohort. Never substitute the older three-study pool.
    bench=pd.read_csv(DATA/'healthy_full_per_seed.csv')
    assert len(bench)==40 and set(bench.cohort)=={'healthy_nonnewborn'}
    bench.to_csv(PLOT_DATA/'healthy_unconditional_per_seed.csv',index=False)
    metrics=['gen_bray_curtis','gen_richness_mse','gen_richness_rmse','gen_cov_offdiag','gen_mmd2_clr']
    summary=bench.groupby(['family','arm'])[metrics].agg(['mean','std','count'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(PLOT_DATA/'healthy_unconditional_summary.csv',index=False)
    models=[(fam,'neural_standard',LABEL[fam]+(' (standard prior)' if fam=='ltn' else '')) for fam in FAMS]+[
        ('ltn','neural_learned','LTN (learned prior)'),('ltn','nonneural_learned','LTN (no neural decoder)')]
    def plot_arm(ax,g,y,color):
        complete=g[g.score_suites_complete]
        if len(complete)==5:
            m,c=mean_ci(g,metric);ax.errorbar(m,y,xerr=c,fmt='o',color=color,capsize=3,ms=7)
        else:
            ax.text(.97,y,f'pending {len(complete)}/5',ha='right',va='center',
                    transform=ax.get_yaxis_transform(),fontsize=12,color=INK)
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.6),layout='constrained')
    for k,(ax,metric,title) in enumerate(zip(axes,['gen_bray_curtis','gen_mmd2_clr'],['Prior Bray–Curtis ↓','Prior CLR-MMD² ↓'])):
        for i,(family,arm,label) in enumerate(models):
            g=bench[(bench.family==family)&(bench.arm==arm)]
            plot_arm(ax,g,i,TEAL if arm=='nonneural_learned' else (BLUE if family=='ltn' else GRAY))
        ax.set(yticks=np.arange(len(models)),yticklabels=[m[2] for m in models],
               xlabel='Five-seed mean ± descriptive 95% t interval',title=title,ylim=(len(models)-.4,-.6))
        ax.tick_params(axis='y',labelleft=(k==0));ax.grid(axis='x',alpha=.15)
    save(fig,'healthy_unconditional')
    nd=bench[bench.family=='ltn']
    nn=nd[nd.arm=='neural_learned'].set_index('seed')
    no=nd[nd.arm=='nonneural_learned'].set_index('seed')
    fig,ax=plt.subplots(figsize=(12.8,3.4),layout='constrained')
    metrics=['gen_bray_curtis','gen_richness_mse','gen_cov_offdiag','gen_mmd2_clr']
    labels=['Bray–Curtis','Richness MSE','Covariance F','CLR-MMD²'];changes=[]
    paired=nn.score_suites_complete & no.score_suites_complete
    for i,(metric,label) in enumerate(zip(metrics,labels)):
        if paired.sum()==5:
            delta=100*(no.loc[paired,metric]/nn.loc[paired,metric]-1)
            mean=delta.mean();ci=2.776445105*delta.std(ddof=1)/np.sqrt(5)
            color=ORANGE if mean>0 else TEAL
            ax.errorbar(mean,i,xerr=ci,fmt='o',color=color,capsize=4,ms=9)
            ax.annotate(f'{mean:+.1f}%',(mean+ci,i),xytext=(7,0),textcoords='offset points',va='center',fontsize=17)
            changes.append(dict(metric=metric,mean_percent_change=mean,ci95_halfwidth=ci,n_pairs=5))
        else:
            ax.text(.97,i,f'pending {int(paired.sum())}/5 pairs',ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=15)
    ax.axvline(0,color=GRAY,lw=1);ax.set(yticks=np.arange(4),yticklabels=labels,ylim=(3.6,-.6),
        xlabel='Paired change in error after removing the neural decoder (%)',xlim=(-8,62))
    ax.grid(axis='x',alpha=.15)
    save(fig,'no_neural_decoder',pd.DataFrame(changes))
    fig,axes=plt.subplots(1,3,figsize=(13.2,4.2),layout='constrained');variants=[('nodec','neural','Output noise',GRAY),('detdec',None,'Zero residual',BLUE),('directcomp',None,'Direct composition',ORANGE)]
    for ax,metric,title in zip(axes,['gen_bray_curtis','gt_bray_curtis','gen_richness_mse'],['Prior Bray–Curtis ↓','Posterior Bray–Curtis ↓','Prior richness MSE ↓']):
        for j,(exp,variant,label,color) in enumerate(variants):
            means_,cis=[],[]
            for fam in ['ln','ltn','pln']:
                g=base[(base.experiment==exp)&(base.family==fam)]
                if variant:g=g[g.variant==variant]
                m,c=mean_ci(g,metric);means_.append(m);cis.append(c)
            ax.bar(np.arange(3)+(j-1)*.24,means_,width=.22,yerr=cis,color=color,label=label,capsize=2)
        ax.set(xticks=np.arange(3),xticklabels=['LN','LTN','PLN'],title=title);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=3,frameon=False,fontsize=11);save(fig,'output_noise')
    for name,variants,metrics in [
        ('output_residual',[('nodec','neural','Stochastic residual',GRAY),('detdec',None,'Zero residual',BLUE)],
         [('gen_bray_curtis','Prior Bray–Curtis ↓'),('gt_bray_curtis','Posterior Bray–Curtis ↓')]),
        ('count_draw',[('detdec',None,'Count draw',BLUE),('directcomp',None,'Direct composition',ORANGE)],
         [('gen_bray_curtis','Prior Bray–Curtis ↓'),('gen_richness_mse','Prior richness MSE ↓')])]:
        fig,axes=plt.subplots(1,2,figsize=(12.8,4.2),layout='constrained');rows=[]
        for ax,(metric,title) in zip(axes,metrics):
            for j,(exp,variant,label,color) in enumerate(variants):
                vals=[];cis=[]
                for fam in ['ln','ltn','pln']:
                    g=base[(base.experiment==exp)&(base.family==fam)]
                    if variant:g=g[g.variant==variant]
                    m,c=mean_ci(g,metric);vals.append(m);cis.append(c)
                    rows.append(dict(decoder=fam,arm=label,metric=metric,mean=m,ci95_halfwidth=c,n_seeds=5))
                ax.bar(np.arange(3)+(j-.5)*.32,vals,width=.30,yerr=cis,color=color,label=label,capsize=3)
            ax.set(xticks=np.arange(3),xticklabels=['LN','LTN','PLN'],title=title);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        axes[0].legend(frameon=False,fontsize=12)
        save(fig,name,pd.DataFrame(rows))


def depth_figures(df):
    depth_all=df[df.experiment=='depth_rerun'].copy()
    root=depth_all[depth_all.depth_arm.isin(['nreads','nreads1k','pois_batch'])].copy()
    policy=[('nreads','Observed',ORANGE),('nreads1k','Observed / 1000',BLUE),('pois_batch','Batch Poisson',TEAL)]
    all_policies=policy+[('pois_global','Global Poisson',GRAY)]
    fig,axes=plt.subplots(1,2,figsize=(13.2,4.3),layout='constrained')
    records=[]
    for ax,metric,title in zip(axes,['gen_bray_curtis','gen_richness_mse'],['Prior Bray–Curtis ↓','Prior richness MSE ↓']):
        for j,(arm,label,color) in enumerate(all_policies):
            vals=[];cis=[]
            for fam in FAMS:
                g=depth_all[(depth_all.condition=='baseline')&(depth_all.family==fam)&(depth_all.depth_arm==arm)]
                per=g.groupby(['seed','cohort'])[metric].mean().groupby('seed').mean();vals.append(per.mean());cis.append(2.776445105*per.std(ddof=1)/np.sqrt(5))
                records.append(dict(decoder=fam,policy=arm,metric=metric,mean=per.mean(),ci95_halfwidth=cis[-1],n_seeds=len(per)))
            ax.errorbar(np.arange(6)+(j-1.5)*.13,vals,yerr=cis,fmt='o',color=color,capsize=3,label=label)
        ax.set(xticks=np.arange(6),xticklabels=[LABEL[f] for f in FAMS],title=title);ax.grid(axis='y',alpha=.15)
        if metric.endswith('mse'):ax.set_yscale('log')
    axes[0].legend(frameon=False,fontsize=11);save(fig,'depth_policies',pd.DataFrame(records))
    overview=[];root_grids={}
    for fam in FAMS:
        z=np.full((3,6),np.nan)
        for i,(arm,_,_) in enumerate(policy):
            ref=root[(root.family==fam)&(root.depth_arm==arm)&(root.condition=='baseline')]
            expected=set(ref.run_dir)
            for j,c in enumerate(CUTS):
                g=ref if c==0 else root[(root.family==fam)&(root.depth_arm==arm)&(root.tail_temp==0)&np.isclose(root.tail_cutoff,c,rtol=1e-10,atol=1e-14)]
                g=g[g.score_suites_complete] if 'score_suites_complete' in g else g
                complete=set(g.run_dir)==expected
                if complete:
                    val=g.groupby(['seed','cohort']).gen_richness_mse.mean().groupby('seed').mean();z[i,j]=val.mean()
                    overview.append(dict(decoder=fam,policy=arm,cutoff=c,mse=val.mean(),n_seeds=5))
        root_grids[fam]=z
    shown_families=['dm','dtm','ltn','plntree']
    fig,axes=plt.subplots(2,2,figsize=(13.8,5.2),layout='constrained')
    for ax,fam in zip(axes.flat,shown_families):
        z=root_grids[fam]
        im=ax.imshow(np.log10(z),vmin=1,vmax=4,cmap='YlOrRd',aspect='auto')
        ax.set(title=LABEL[fam],xticks=np.arange(6),xticklabels=CL,
               yticks=np.arange(3),yticklabels=[p[1] for p in policy])
        ax.tick_params(axis='both',labelsize=14)
        ax.tick_params(axis='y',labelleft=ax in axes[:,0])
        ax.set_xticks(np.arange(7)-.5,minor=True);ax.set_yticks(np.arange(4)-.5,minor=True)
        ax.grid(which='minor',color='white',linewidth=.4);ax.tick_params(which='minor',bottom=False,left=False)
        for i,j in np.ndindex(z.shape):
            ax.text(j,i,'—' if not np.isfinite(z[i,j]) else f'{z[i,j]:.0f}',
                    ha='center',va='center',fontsize=13,
                    color='white' if np.isfinite(z[i,j]) and z[i,j]>2000 else INK)
    fig.colorbar(im,ax=axes,shrink=.85,label='log10 prior richness MSE')
    save(fig,'root_thresholds',pd.DataFrame(overview))
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.0),layout='constrained')
    for ax,fam in zip(axes,['dm','ltn']):
        z=np.full((3,6),np.nan)
        for record in overview:
            if record['decoder']==fam:
                i=[p[0] for p in policy].index(record['policy']);j=CUTS.index(record['cutoff'])
                z[i,j]=record['mse']
        im=ax.imshow(np.log10(z),vmin=1,vmax=4,cmap='YlOrRd',aspect='auto')
        ax.set(title=LABEL[fam]+': prior richness MSE',xticks=np.arange(6),xticklabels=CL,
               yticks=np.arange(3),yticklabels=[p[1] for p in policy],xlabel='Fixed probability cutoff')
        for i,j in np.ndindex(z.shape):
            ax.text(j,i,'—' if not np.isfinite(z[i,j]) else f'{z[i,j]:.0f}',ha='center',va='center',fontsize=13,
                    color='white' if np.isfinite(z[i,j]) and z[i,j]>2000 else INK)
    fig.colorbar(im,ax=axes,shrink=.8,label='log10 prior richness MSE')
    save(fig,'root_thresholds_focus')
    hi=df[(df.experiment=='depth_hi')&(df.family=='ltn')]
    depths=[('N1k',1_000,'1k'),('N100k',100_000,'100k'),('N1m',1_000_000,'1M'),
            ('N10m',10_000_000,'10M'),('N50m',50_000_000,'50M'),
            ('N100m',100_000_000,'100M')]
    metrics=[('gen_bray_curtis','bray_curtis','Prior Bray–Curtis ↓','.3f'),
             ('gen_richness_mse','mse','Prior richness MSE ↓','.0f'),
             ('gen_cov_offdiag','covariance_f','Prior covariance F (×10⁻²) ↓','.2f'),
             ('gen_mmd2_clr','clr_mmd2','Prior CLR-MMD² ↓','.3f')]
    expected={(cohort,seed) for cohort in COHORTS for seed in range(5)}
    rows=[]
    for depth,n,label in depths:
        for c in CUTS:
            g=hi[(hi.depth_arm==depth)&(hi.condition=='baseline')] if c==0 else hi[(hi.depth_arm==depth)&(hi.tail_temp==0)&np.isclose(hi.tail_cutoff,c,rtol=1e-10,atol=1e-14)]
            available=(len(g)==20 and set(zip(g.cohort,g.seed))==expected
                       and g.score_suites_complete.all())
            below_one=(c>0 and n*c<1.-1e-12)
            row=dict(depth=depth,count_depth=n,cutoff=c,available=available,
                     displayed=available and not below_one,
                     white_reason='matched scores unavailable' if not available else
                                  ('N * cutoff < 1' if below_one else ''))
            for source,key,_,_ in metrics:
                row[key]=g[source].mean() if available else np.nan
            row['rmse']=g.gen_richness_rmse.mean() if available else np.nan
            rows.append(row)
    summary=pd.DataFrame(rows)
    fig,axes=plt.subplots(2,2,figsize=(12.8,5.9),layout='constrained')
    cmap=plt.get_cmap('YlOrRd').copy();cmap.set_bad('white')
    for ax,(_,key,title,fmt) in zip(axes.flat,metrics):
        values=summary[key].to_numpy().reshape(len(depths),len(CUTS))
        if key=='covariance_f':values=values*100
        shown=summary.displayed.to_numpy().reshape(len(depths),len(CUTS))
        masked=np.ma.masked_where(~shown,values)
        valid=values[shown]
        norm=matplotlib.colors.LogNorm(vmin=valid.min(),vmax=valid.max()) if key=='mse' else matplotlib.colors.Normalize(vmin=valid.min(),vmax=valid.max())
        im=ax.imshow(masked,cmap=cmap,norm=norm,aspect='auto')
        ax.set(title=title,xticks=np.arange(6),xticklabels=CL,
               yticks=np.arange(len(depths)),yticklabels=[d[2] for d in depths])
        ax.tick_params(axis='both',labelsize=16)
        for i,j in np.ndindex(values.shape):
            if shown[i,j]:
                ax.text(j,i,format(values[i,j],fmt),ha='center',va='center',fontsize=16,
                        color='white' if norm(values[i,j])>.68 else INK)
        bar=fig.colorbar(im,ax=ax,fraction=.035,pad=.025)
        bar.ax.tick_params(labelsize=12)
    for ax in axes[1]:ax.set_xlabel('Fixed probability cutoff',fontsize=16)
    save(fig,'best_fixed_depth',summary)
    summary=pd.DataFrame(rows);best=summary[summary.displayed].sort_values('mse').iloc[0]
    root_ready=len(overview)==6*3*6
    (OUT/'summary.tex').write_text('\\newcommand{\\BestFixedDepth}{'+{'N1k':'1k','N100k':'100k','N1m':'1M','N10m':'10M','N50m':'50M','N100m':'100M'}[best.depth]+'}\n'+
      '\\newcommand{\\BestFixedCutoff}{'+('no cutoff' if best.cutoff==0 else '$10^{'+str(round(np.log10(best.cutoff)))+'}$')+'}\n'+
      f'\\newcommand{{\\BestFixedMSE}}{{{best.mse:.1f}}}\n'+f'\\newcommand{{\\BestFixedRMSE}}{{{best.rmse:.2f}}}\n'+
      '\\newcommand{\\RootSweepState}{'+('Full root-policy sweep complete' if root_ready else 'Full root-policy sweep incomplete; dashes await validated results')+'}\n')
    return root_ready


def axis_backups():
    # Legacy temperature scores are averaged RMSE; never square them into MSE.
    path=ROOT/'overleaf_upload/thesis/thesis_assets/holdout/sec331_temperature.tex'
    records=[]
    for line in path.read_text().splitlines():
        if not line.startswith(r'\shortstack[l]{LTN'):continue
        cells=line.split(' & ');arm=tex_label(cells[1])
        for cohort,cell in zip(CN+['HMC'],cells[2:]):
            pairs=PAIR.findall(cell)
            if pairs:
                records.append(dict(arm=arm,cohort=cohort,prior_bc=number(pairs[0][0]),prior_richness_rmse=number(pairs[1][0])))
    td=pd.DataFrame(records);arms=list(td.arm.drop_duplicates());reference=arms[0]
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.4),layout='constrained')
    for ax,metric,title in zip(axes,['prior_bc','prior_richness_rmse'],['Prior Bray–Curtis','Prior richness RMSE']):
        base=td[td.arm==reference].set_index('cohort')[metric]
        z=np.array([[(td[(td.arm==arm)&(td.cohort==cohort)][metric].iloc[0]/base[cohort] if cohort in base.index else np.nan) for cohort in CN+['HMC']] for arm in arms[1:]])
        im=ax.imshow(np.log2(z),cmap='RdBu_r',norm=TwoSlopeNorm(0,vmin=-1,vmax=1),aspect='auto')
        ax.set(title=title,xticks=np.arange(5),xticklabels=CN+['HMC'],yticks=np.arange(4),yticklabels=arms[1:])
        ax.tick_params(axis='x',rotation=25)
        for i,j in np.ndindex(z.shape):ax.text(j,i,'—' if not np.isfinite(z[i,j]) else f'{z[i,j]:.2f}',ha='center',va='center',fontsize=13)
    fig.colorbar(im,ax=axes,shrink=.8,label='log₂(error / T=1 reference)')
    save(fig,'temperature_axis',td)
    nd=pd.read_csv(DATA/'noz_mini_per_seed.csv')
    selected=['dm','dtm','ln_glasso1','ltn_glasso1','pln_lowrank','plntree_diag']
    rows=[];fig,axes=plt.subplots(1,2,figsize=(12.8,4.3),layout='constrained')
    for ax,metric,title in zip(axes,['gen_F','pooled_gen_F'],['Within-study covariance F ↓','Pooled covariance F ↓']):
        for offset,arm,label,color in [(-.09,'west5_noz','Study map off',ORANGE),(.09,'west5_z','Study map on',BLUE)]:
            for i,cell in enumerate(selected):
                g=nd[(nd.cohort_arm==arm)&(nd.cell==cell)][metric]
                assert len(g)==3
                ci=4.302652729911275*g.std(ddof=1)/np.sqrt(3)
                ax.errorbar(g.mean(),i+offset,xerr=ci,fmt='o',color=color,capsize=3)
                rows.append(dict(cell=cell,arm=arm,metric=metric,mean=g.mean(),ci95_halfwidth=ci,n_seeds=3))
            ax.plot([],[],'o',color=color,label=label)
        ax.set(title=title,yticks=np.arange(6),yticklabels=['DM','DTM','LN (GL 1)','LTN (GL 1)','PLN (rank 8)','PLN–Tree (diag.)']);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    axes[0].legend(frameon=False,fontsize=12)
    save(fig,'no_study_map_covariance',pd.DataFrame(rows))


def main():
    FIG.mkdir(parents=True,exist_ok=True);PLOT_DATA.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(DATA/'new_results_per_seed.csv',dtype={'count_depth':str},low_memory=False)
    eda();legacy();hmc_existing();controls(df);ready=depth_figures(df);axis_backups()
    source_paths=[DATA/'new_results_per_seed.csv',ROOT/'overleaf_upload/thesis/thesis_assets/table_3_1.json']
    source_paths+=list((ROOT/'overleaf_upload/thesis/thesis_assets/holdout').glob('sec331_*.tex'))
    report=dict(main_slides=12,root_sweep_complete=ready,figures=[p.name for p in FIG.glob('*.pdf')],
      main_experimental_axes=['decoder','constant covariance','study map architecture','sample-dependent covariance',
        'loss and KL schedule','latent prior','stochastic study effect','study conditioning off','neural decoder',
        'output residual','final count draw','tree labels','root-count policy','hard probability cutoff'],
      backup_experimental_axes=['tail temperature','study-map covariance pilot'],
      sources=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in source_paths],
      legacy_snapshot='Older table values are supplied snapshots; original DSI score files remain unavailable.',
      aggregation='Average settings within cohort/seed, then cohorts, then five seeds. No incomplete full-sweep cell is plotted.')
    (OUT/'data/figure_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Presentation figures generated; root-policy full grid complete:',ready,flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python
"""Render new experiments in the existing cohort-column thesis table style."""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from table_style import style_rows
from table_unstack import unstack  # cohort blocks, one column per metric (no stacked cells)
from table_captions import apply as apply_captions  # author-approved captions by label
from thesis_editorial import clean_caption

ROOT=Path(__file__).resolve().parent.parent
ASSETS=ROOT/'overleaf_upload/thesis/thesis_assets'
DATA=ROOT/'outputs/thesis_supplements/data'
FAMILIES=['dm','dtm','ln','ltn','pln','plntree']
FAM=dict(dm='DM',dtm='DTM',ln='LN',ltn='LTN',pln='PLN',plntree='PLN--Tree')
COHORTS=[('combined4','cMD--4'),('combined10','cMD--10'),
         ('disease_nonnewborn','Disease'),('healthy_nonnewborn','Healthy')]
HEALTHY=[('LLD','unconditional','LifeLinesDeep'),('Mehta','unconditional','Mehta'),
         ('Xie','unconditional','Xie'),('pooled','unconditional',r'\shortstack{Pooled\\uncond.}'),
         ('pooled','linear',r'\shortstack{Pooled\\linear}'),
         ('pooled','film',r'\shortstack{Pooled\\FiLM}'),
         ('pooled','mhattn',r'\shortstack{Pooled\\mhattn}')]
HSINGLE_STUDIES=36   # every healthy-cohort study, each fit on its own (gen_healthy_single.py)
FIXED_DEPTHS=[('N1k','1k'),('N100k','100k'),('N1m','1M'),('N10m','10M'),('N50m','50M'),('N100m','100M')]
MEASURES=[('gen_bray_curtis','gt_bray_curtis',4),
          ('gen_richness_mse','gt_richness_mse',1),
          ('gen_richness_rmse','gt_richness_rmse',2),
          ('gen_cov_offdiag','gt_cov_offdiag',4),
          ('gen_mmd2_clr','gt_mmd2_clr',4)]
LEGEND=(r'Cells list Bray--Curtis, richness MSE (taxa$^2$), richness RMSE (taxa), '
        r'off-diagonal covariance distance $F$, and CLR-MMD$^2$, one per line; '
        r'each line is prior generation / posterior reconstruction. '
        r'Entries are five-seed means; lower is better. '
        r'Bold marks the stated comparison-specific minima on each side. '
        r'Per-seed scores and uncertainty summaries are supplied as CSV. '
        r'Dashes mark cells awaiting all five seeds and all scoring suites. ')


def cutoff_label(cutoff):
    return 'None' if cutoff==0 else r'$10^{'+str(round(np.log10(cutoff)))+'}$'


def means(group, expected=5):
    if len(group)!=expected or group.seed.nunique()!=expected:
        return None
    if 'score_suites_complete' in group and not group.score_suites_complete.all():return None
    return {key:float(group[key].mean()) if key in group and np.isfinite(group[key].to_numpy(float)).all() else np.nan
            for pair in MEASURES for key in pair[:2]}


def study_means(group, n_studies=HSINGLE_STUDIES):
    """Equal-weight mean over studies of each study's five-seed mean; None
    until every study has all five seeds and all scoring suites."""
    per_study=[means(g) for _,g in group.groupby('cohort')]
    if len(per_study)!=n_studies or any(m is None for m in per_study):
        return None
    return {key:float(np.mean([m[key] for m in per_study])) for key in per_study[0]}


def cohort_groups(group):
    return [group[group.cohort==name] for name,_ in COHORTS]


def healthy_groups(group):
    return [group[(group.cohort==name)&(group.uz==uz)] for name,uz,_ in HEALTHY]


def matrix(filename,title,caption,label,leading,columns,rows,groups,*,prior_only=False):
    """Rows contain leading labels, one metric dictionary per column, and bold groups."""
    nlead=len(leading);ncols=len(columns);total=nlead+ncols
    spec='l'*nlead+' '+(' >{\\columncolor{cmdtint}}c'*ncols)
    def header():
        return [' & '.join(leading+columns)+r' \\',
                ' & '.join(['']*nlead)+r' & \multicolumn{'+str(ncols)+
                r'}{>{\columncolor{cmdtint}}c}{\tiny cMD --- shotgun, species} \\']
    note=LEGEND
    if prior_only:
        note=note.replace('each line is prior generation / posterior reconstruction.',
                          'only prior generation was scored, so each line has one value.')
    minima={};counts=Counter()
    for _,values,comparison in rows:
        for col,cell in enumerate(values):
            if cell is None:continue
            for key,value in cell.items():
                if np.isfinite(value):
                    token=(comparison,col,key)
                    counts[token]+=1
                    minima[token]=min(value,minima.get(token,float('inf')))
    font=r'{\fontsize{5}{6}\selectfont' if ncols>4 else r'{\tiny'
    lines=['% Generated in the original cohort-column / stacked-metric table style.',
           font,r'\setlength{\tabcolsep}{1.4pt}',r'\renewcommand{\arraystretch}{1.08}',
           r'\begin{longtable}{@{}'+spec+r'@{}}',
           r'\caption['+title+']{'+caption+' '+note+r'}\label{'+label+r'}\\',
           r'\toprule',*header(),r'\midrule',r'\endfirsthead',
           r'\multicolumn{'+str(total)+r'}{c}{\tablename\ \thetable\ continued} \\',
           r'\toprule',*header(),r'\midrule',r'\endhead',
           r'\midrule \multicolumn{'+str(total)+r'}{r}{\footnotesize continued} \\',
           r'\endfoot',r'\bottomrule',r'\endlastfoot']
    previous=None
    for labels,values,comparison in rows:
        block=groups(labels)
        if previous is not None and block!=previous:lines.append(r'\midrule')
        previous=block
        cells=[]
        for col,cell in enumerate(values):
            if cell is None:
                cells.append('---');continue
            entries=[]
            for gen,gt,digits in MEASURES:
                parts=[]
                for key in [gen] if prior_only else [gen,gt]:
                    value=cell.get(key,np.nan)
                    text='---' if not np.isfinite(value) else f'{value:.{digits}f}'
                    if np.isfinite(value) and counts[comparison,col,key]>1 and value==minima.get((comparison,col,key)):
                        text=r'\best{'+text+'}'
                    parts.append(text)
                entries.append(' / '.join(parts))
            cells.append(r'\shortstack{'+r'\\'.join(entries)+'}')
        lines.append(' & '.join(labels+cells)+r' \\')
    lines.extend([r'\end{longtable}','}'])
    (ASSETS/filename).write_text(apply_captions(clean_caption(style_rows(unstack('\n'.join(lines)))+'\n',filename)))


def render_all(df,allow_incomplete=False,matched_depth=None):
    baseline=df[df.condition=='baseline']
    rows=[]
    for fam in FAMILIES:
        group=baseline[(baseline.experiment=='uncond')&(baseline.family==fam)]
        rows.append(([FAM[fam]],[means(g) for g in cohort_groups(group)],'all decoders'))
    matrix('new_uncond.tex','Unconditional decoders.',
        r'Unconditional models at the previously selected Table-3 specifications, '
        r'100,000 reads and a standard Normal prior. Study conditioning is disabled '
        r'in the encoder and $u\to z$ map; the neural decoder remains. '
        r'Each study is evaluated against the same pooled generator.',
        'tab:new-uncond',['Model'],[c[1] for c in COHORTS],rows,lambda labels:'all')
    rows=[]
    for fam in FAMILIES:
        for variant,shown in [('neural','Neural decoder'),('decoder-free','Decoder-free')]:
            group=baseline[(baseline.experiment=='nodec')&(baseline.family==fam)&(baseline.variant==variant)]
            if len(group):rows.append(([FAM[fam],shown],[means(g) for g in healthy_groups(group)],fam))
    matrix('new_nodec.tex','Decoder-free generation.',
        r'All seven healthy-study dataset/map settings are shown separately. '
        r'The decoder-free latent has $K$ or $K-1$ coordinates, compared with 16 '
        r'for the neural model; PLN--Tree has only a neural reference. '
        r'Bold compares decoder variants within each decoder and column.',
        'tab:new-nodec',['Model','Decoder'],[c[2] for c in HEALTHY],rows,lambda labels:labels[0])
    rows=[]
    single=baseline[(baseline.experiment=='hsingle')&(baseline.uz=='unconditional')]
    for fam in FAMILIES:
        for variant,shown in [('neural','Neural decoder'),('decoder-free','Decoder-free')]:
            group=single[(single.family==fam)&(single.variant==variant)]
            if fam=='plntree' and variant=='decoder-free':continue   # PLN-Tree has only a neural arm
            rows.append(([FAM[fam],shown],[study_means(group)],fam))
    matrix('new_healthy_single.tex','Healthy studies, each fit alone.',
        r'Each of the 36 healthy-cohort studies is fit on its own as a one-batch dataset on the '
        r'shared 137 taxa, so there is no study map and the decoder-free arm has no neural '
        r'component in generation. Cells average the 36 studies, each a five-seed mean. '
        r'Bold compares decoder variants within each decoder.',
        'tab:new-healthy-single',['Model','Decoder'],['Healthy'],rows,lambda labels:labels[0])
    for filename,label,title,variants,description in [
        ('new_output_noise.tex','tab:new-output-noise','Output-residual ablation.',
         [('nodec','neural','Stochastic'),('detdec',None,'Zero residual')],
         r'Neural decoder retained; rank-8 output residual versus zero residual. Count sampling is retained.'),
        ('new_directcomp.tex','tab:new-directcomp','Direct compositions.',
         [('detdec',None,'Count draw'),('directcomp',None,'Direct composition')],
         r'Identical zero-residual checkpoints evaluated with count draws or direct compositions; '
         r'training retains the count distribution.')]:
        rows=[]
        for fam in ['ln','ltn','pln']:
            for experiment,variant,shown in variants:
                group=baseline[(baseline.experiment==experiment)&(baseline.family==fam)]
                if variant:group=group[group.variant==variant]
                rows.append(([FAM[fam],shown],[means(g) for g in healthy_groups(group)],fam))
        matrix(filename,title,description+r' All dataset/map settings are retained. '
            r'Bold compares output variants within each decoder and column.',
            label,['Model','Output'],[c[2] for c in HEALTHY],rows,lambda labels:labels[0])
    rows=[]
    for fam in ['ln','ltn','pln']:
        for experiment,shown in [('detdec','Counts'),('directcomp','Direct')]:
            for cutoff in [0.,.0001,.001,.01]:
                group=df[(df.experiment==experiment)&(df.family==fam)]
                group=group[group.condition=='baseline'] if cutoff==0 else group[(group.tail_temp==0)&np.isclose(group.tail_cutoff,cutoff)]
                rows.append(([FAM[fam],shown,cutoff_label(cutoff)],
                    [means(g) for g in healthy_groups(group)],(fam,shown)))
    matrix('new_deterministic_threshold.tex','Thresholded deterministic compositions.',
        r'All seven healthy-study settings, with zero output residual and count or '
        r'direct outputs. Values below fixed probability cutoff $c$ are zeroed and '
        r'the remaining composition is renormalized. Bold compares cutoffs within '
        r'each decoder/output mode and column.',
        'tab:new-deterministic-threshold',['Model','Output','$c$'],
        [c[2] for c in HEALTHY],rows,lambda labels:(labels[0],labels[1]))

    definitions=ast.parse((ROOT/'experiments/gen_cmd_uncond.py').read_text())
    selected=next(ast.literal_eval(n.value) for n in definitions.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='TABLE3' for t in n.targets))
    selected={(c,c+'_'+stem) for c,settings in selected.items() for stem in settings}
    depth=baseline[baseline.experiment=='depth_rerun'].copy()
    depth['cell']=depth.run_dir.map(lambda p:Path(p).name)
    depth['root']=depth.source_run_dir.str.split('/').str[3]
    depth=depth[(depth.root=='sec331_100k')&pd.Series([(c,n) in selected for c,n in zip(depth.cohort,depth.cell)],index=depth.index)]
    rows=[]
    for fam in FAMILIES:
        for arm,shown in [('nreads','Full library'),('nreads1k','Scaled empirical'),
                          ('pois_global','Global Poisson'),('pois_batch','Study Poisson')]:
            group=depth[(depth.family==fam)&(depth.depth_arm==arm)]
            rows.append(([FAM[fam],shown],[means(g) for g in cohort_groups(group)],fam))
    matrix('new_depth.tex','Expanded depth sensitivity.',
        r'Previously selected Table-3 specifications under four depth laws. '
        r'Scaled empirical depth uses $R/1000$ with the smooth 10,000-read floor; '
        r'Poisson arms change generation depths on the scaled training data. '
        r'All cohort columns remain separate. The full 404-specification-per-law '
        r'sweep is supplied as CSV. Bold compares depth laws within decoder and cohort.',
        'tab:new-depth',['Model','Depth law'],[c[1] for c in COHORTS],rows,lambda labels:labels[0])

    hi=df[df.experiment=='depth_hi']
    probability_groups=[]
    for cutoff in [0.,.000001,.00001,.0001,.001,.01]:
        group=hi[hi.condition=='baseline'] if cutoff==0 else hi[(hi.tail_temp==0)&np.isclose(hi.tail_cutoff,cutoff)]
        group=group.copy();group['probability_cutoff']=cutoff
        probability_groups.append(group)
    probability=pd.concat(probability_groups,ignore_index=True)
    metric_keys=[key for measure in MEASURES for key in measure[:2]]
    complete_overview=probability.groupby(['family','probability_cutoff']).filter(
        lambda g:len(g)==80 and g.score_suites_complete.all())
    per_seed=complete_overview.groupby(['family','probability_cutoff','seed'])[metric_keys].mean()
    overview=per_seed.groupby(['family','probability_cutoff']).agg(['mean','std','count'])
    overview.columns=['_'.join(key) for key in overview.columns]
    for key in metric_keys:
        overview[key+'_ci95_halfwidth']=2.776445105*overview[key+'_std']/np.sqrt(5)
    overview.reset_index().to_csv(DATA/'depth_probability_overview.csv',index=False)
    # The probability grid adds the fixed 1k/100k arms (depth_lo, same protocol);
    # the nominal-read control and the overview above stay on depth_hi alone.
    fixed=df[df.experiment.isin(['depth_hi','depth_lo'])]
    for nominal in [False,True]:
        rows=[]
        source=hi if nominal else fixed
        depths=FIXED_DEPTHS[2:] if nominal else FIXED_DEPTHS
        for fam in FAMILIES:
            for depth_arm,depth_shown in depths:
                for cutoff in ([0.,10.,100.,1000.] if nominal else [0.,.000001,.00001,.0001,.001,.01]):
                    group=source[(source.family==fam)&(source.depth_arm==depth_arm)]
                    if cutoff==0:group=group[group.condition=='baseline']
                    else:
                        amount=group.tail_cutoff*pd.to_numeric(group.count_depth) if nominal else group.tail_cutoff
                        group=group[(group.tail_temp==0)&np.isclose(amount,cutoff)]
                    cells=[means(g) for g in cohort_groups(group)]
                    if not allow_incomplete:assert all(c is not None for c in cells),(fam,depth_arm,cutoff,nominal)
                    shown=('None' if cutoff==0 else str(int(cutoff))) if nominal else cutoff_label(cutoff)
                    rows.append(([FAM[fam],depth_shown,shown],cells,(fam,depth_arm)))
        assert len(rows)==len(depths)*(4 if nominal else 6)*6
        if nominal:
            filename,title,label='new_threshold_nominal.tex','Nominal-read threshold control.','tab:new-threshold-nominal'
            caption=(r'Earlier nominal-read threshold control: $c=t/N_{\rm nominal}$. '
                r'PLN/PLN--Tree generate variable totals, so $t$ is not their per-sample read cutoff. '
                r'All four depths, four cutoff settings, six decoders and four cohorts are shown. '
                r'Bold compares cutoffs at fixed decoder, depth and cohort.')
            leading=['Model','Depth','$t$ (nominal reads)']
        else:
            filename,title,label='new_threshold.tex','Fixed-probability detection thresholds.','tab:new-threshold'
            caption=(r'Hard probability cutoffs at every tested fixed depth. The same '
                r'$c\in\{10^{-6},10^{-5},10^{-4},10^{-3},10^{-2}\}$ is used at 1k, 100k, 1M, 10M, 50M and 100M '
                r'reads for every decoder; None is the unmodified reference. Taxa '
                r'with $p_k<c$ are set to zero and the remaining probabilities are '
                r'renormalized before output sampling. If all taxa are below $c$, '
                r'the largest probabilities are retained. Training and real test '
                r'profiles are unchanged. Bold compares cutoffs at fixed decoder, depth and cohort.')
            leading=['Model','Depth','$c$ (probability)']
        matrix(filename,title,caption,label,leading,[c[1] for c in COHORTS],rows,
               lambda labels:(labels[0],labels[1]))
    # The full decoder/depth/threshold grid contains the former LTN-only summary.
    (ASSETS/'new_ltn_threshold_depth.tex').unlink(missing_ok=True)

    # Keep every depth policy/cutoff/decoder/cohort visible while the full
    # 404-setting sweep is running; a cell waits for all five scored seeds.
    broad=df[(df.experiment=='depth_rerun')&df.depth_arm.isin(['nreads','nreads1k','pois_batch'])].copy()
    broad['source_root']=broad.source_run_dir.str.split('/').str[3]
    stems={'dm':'dm_uzmhattn','dtm':'dtm_uzmhattn','ln':'ln_glasso1_uzmhattn',
           'ltn':'ltn_glasso1_uzmhattn','pln':'pln_lowrank_uzmhattn','plntree':'plntree_lowrank_uzmhattn'}
    broad=broad[(broad.source_root=='sec331_100k')&pd.Series([
        Path(run).name==cohort+'_'+stems[family] for run,cohort,family in
        zip(broad.run_dir,broad.cohort,broad.family)],index=broad.index)]
    rows=[]
    for fam in FAMILIES:
        for arm,shown in [('nreads','Observed'),('nreads1k','Observed / 1000'),('pois_batch','Batch Poisson')]:
            for cutoff in [0.,1e-6,1e-5,1e-4,1e-3,1e-2]:
                group=broad[(broad.family==fam)&(broad.depth_arm==arm)]
                group=group[group.condition=='baseline'] if cutoff==0 else group[(group.tail_temp==0)&np.isclose(group.tail_cutoff,cutoff,rtol=1e-10,atol=1e-14)]
                rows.append(([FAM[fam],shown,cutoff_label(cutoff)],
                             [means(g) for g in cohort_groups(group)],(fam,arm)))
    matrix('new_root_probability.tex','Observed and Poisson depth threshold sweeps.',
        r'Fixed probability cutoffs under observed library depth, scaled observed depth, '
        r'and batch-wide Poisson depth. Scaled depth uses the existing smooth 10,000-read floor. '
        r'Poisson models use the scaled training data. This table pins multi-head attention, '
        r'GL $\lambda=1$ for LN/LTN, rank 8 for PLN/PLN--Tree and conjugate DM/DTM. '
        r'The full sweep covers all 404 source settings under all three policies. '
        r'Bold compares cutoffs within decoder, policy and cohort.',
        'tab:new-root-probability',['Decoder','Depth policy','$c$'],[c[1] for c in COHORTS],rows,
        lambda labels:(labels[0],labels[1]))

    rows=[]
    for variant,shown in [('phylo','Phylogenetic'),('random','Shuffled labels')]:
        group=baseline[(baseline.experiment=='randtree')&(baseline.variant==variant)]
        rows.append(([shown],[means(g) for g in cohort_groups(group)],'tree labels'))
    matrix('new_randtree.tex','Randomized-tree control.',
        r'LTN with phylogenetic or shuffled tip labels at fixed topology and branch '
        r'lengths. Five paired split/training seeds use one permutation each; '
        r'covariance and study maps retain the selected specifications. '
        r'Bold compares tree labels within cohort. This is a robustness control, '
        r'not a calibrated permutation test.',
        'tab:new-randtree',['Tree labels'],[c[1] for c in COHORTS],rows,lambda labels:'all',prior_only=True)
    audit=ROOT/'outputs/_audit/generation_20261107/ltn_100k_scaled_scores.csv'
    d=pd.read_csv(audit) if matched_depth is None else matched_depth.copy()
    d['gen_richness_mse']=d.gen_richness_sq
    rows=[]
    for arm,shown in [('fixed100k','Fixed 100k'),('scaled','Scaled empirical')]:
        group=d[d.arm==arm]
        rows.append(([shown],[means(g) for g in cohort_groups(group)],'depth'))
    matrix('new_ltn_matched_depth.tex','Matched LTN depth audit.',
        r'Existing LTN checkpoints rescored with identical prior-only code, '
        r'one CPU thread and shared MMD bandwidths from the 100k real reference. '
        r'Held-out identities match; each arm has its own resampled reference counts. '
        r'Bold compares depths within cohort.',
        'tab:new-ltn-matched-depth',['Depth'],[c[1] for c in COHORTS],rows,lambda labels:'all',prior_only=True)
    d.drop(columns=['gen_richness_sq']).to_csv(DATA/'ltn_matched_depth_per_seed.csv',index=False)


def render_noz(df):
    """The covariance-only pilot uses the same columns, rules and paired notation."""
    names=[('lld_noz',r'\shortstack{LifeLinesDeep\\no study map}'),
           ('west5_noz',r'\shortstack{West5\\no study map}'),
           ('west5_z',r'\shortstack{West5\\mhattn}')]
    rows=[]
    settings=[('dm','dm','conjugate'),('dtm','dtm','conjugate')]
    settings += [(fam,fam+'_'+cov,shown) for fam in ['ln','ltn','pln']
                 for cov,shown in [('lowrank','rank 8'),('glasso1',r'GL $\lambda=1$'),
                                   ('glasso10',r'GL $\lambda=10$'),('glasso100',r'GL $\lambda=100$')]]
    settings += [('plntree','plntree_diag','diagonal')]
    for fam,cell,covariance in settings:
        rows.append([FAM[fam],covariance]+[df[(df.cohort_arm==arm)&(df.cell==cell)] for arm,_ in names])
    text=[r'% Same cohort-column, paired-value and row-rule style as the original tables.',
          r'{\tiny',r'\setlength{\tabcolsep}{1.4pt}',r'\renewcommand{\arraystretch}{1.08}',
          r'\begin{longtable}{@{}ll'+r' >{\columncolor{cmdtint}}c'*3+r'@{}}',
          r'\caption[No-study-map covariance pilots.]{Covariance-only pilots at full library depth, '
          r'with neural decoders retained. All 15 decoder/covariance specifications '
          r'are shown for each cohort/arm. '
          r'The first line is within-study $F$ (prior / posterior), and the second '
          r'is pooled prior $F$ for West5. Entries are three-seed means. Richness '
          r'was not scored in this pilot. Model-free references use zero off-diagonal '
          r'covariance, independently permuted and renormalized taxa, or training rows. '
          r'Dashes indicate an inapplicable metric. Lower is better.}'
          r'\label{tab:new-noz-mini}\\',r'\toprule',
          'Model/reference & Covariance & '+' & '.join(name for _,name in names)+r' \\',r'\midrule',r'\endfirsthead',
          r'\multicolumn{5}{c}{\tablename\ \thetable\ continued} \\',r'\toprule',
          'Model/reference & Covariance & '+' & '.join(name for _,name in names)+r' \\',r'\midrule',r'\endhead',
          r'\midrule\multicolumn{5}{r}{\footnotesize continued}\\',r'\endfoot',r'\bottomrule',r'\endlastfoot']
    def value(group,key):
        return '---' if key not in group or group[key].isna().all() else f'{group[key].mean():.4f}'
    previous=None
    for label,covariance,*groups in rows:
        if previous is not None and label!=previous:text.append(r'\midrule')
        previous=label
        cells=[r'\shortstack{'+value(g,'gen_F')+' / '+value(g,'gt_F')+r'\\'+value(g,'pooled_gen_F')+'}' for g in groups]
        text.append(' & '.join([label,covariance]+cells)+r' \\')
    text.append(r'\midrule')
    for key,label in [('zero_cov','Zero covariance'),('colperm','Permuted taxa'),('train_rows','Training rows')]:
        cells=[]
        for arm,_ in names:
            g=df[(df.cohort_arm==arm)&(df.cell=='dm')]
            cells.append(r'\shortstack{'+value(g,'base_'+key)+r' / ---\\'+value(g,'pooled_base_'+key)+'}')
        text.append(' & '.join([label,'---']+cells)+r' \\')
    text.extend([r'\end{longtable}','}'])
    (ASSETS/'new_noz_mini.tex').write_text(clean_caption(style_rows('\n'.join(text))+'\n','new_noz_mini.tex'))

#!/usr/bin/env python
"""Rank all authorized beta rounds on validation and prepare matched study fits."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'experiments'))
from thesis_completion_data import OUT,beta_cases,metric,atomic_json,STUDIES


def plugin_F():
    """run_dir -> plug-in F_p (methods definition, proportions) stored by the beta sweep scorers."""
    import glob
    F={}
    for f in glob.glob(str(ROOT/'outputs/beta_schedules*/_scores/*.json'))+glob.glob(str(ROOT/'outputs/beta_prior_sweep/_scores/*.json')):
        s=json.loads(Path(f).read_text())
        if 'F' in s:F[s['run_dir'].rstrip('/')]=s['F']
    with (ROOT/'outputs/thesis_beta_20261110/per_seed.csv').open() as fh:
        for r in csv.DictReader(fh):F.setdefault(r['run_dir'].rstrip('/'),float(r['F']))
    return F


def collect():
    records=[];missing=[];Fp=plugin_F()
    for r in beta_cases():
        run=ROOT/r['run_dir'];a=metric(run,'prior');b=metric(run,'posterior')
        val=run/'metrics_beta_validation.json'
        if a is None or b is None or not val.exists():
            missing.append(dict(run_dir=r['run_dir'],prior=a is not None,posterior=b is not None,validation=val.exists()))
            continue
        v=json.loads(val.read_text());assert v['eval_split']=='validation'
        vr=run/'metrics_beta_validation_recon.json'
        val_recon=json.loads(vr.read_text())['bc_paired'] if vr.exists() else np.nan
        records.append(dict(r,bc=a['bc_energy'],cov_clr=a.get('clr_rel_off',np.nan),cov_prop=a['prop_rel_off'],F_prop=Fp.get(r['run_dir'].rstrip('/'),np.nan),richness=a['richness_rmse'],
            posterior_bc=b['bc_paired'],posterior_cov_clr=b.get('clr_rel_off',np.nan),
            validation_bc=v['bc'],validation_recon_bc=val_recon,validation_cov_clr=v.get('cov_clr',np.nan),validation_ids_sha1=v['validation_ids_sha1'],
            reference_train=a.get('ref_train_clr_rel_off'),reference_shuffled=a.get('ref_shuffled_clr_rel_off')))
    OUT.mkdir(exist_ok=True,parents=True)
    d=pd.DataFrame(records);d.to_csv(OUT/'beta_all_rounds_per_seed.csv',index=False)
    atomic_json(OUT/'beta_coverage.json',dict(planned=len(beta_cases()),scored=len(records),missing=missing))
    if not d.empty:
        summary=d.groupby(['prior','family','schedule_arm'],sort=False)[
            ['bc','cov_prop','cov_clr','posterior_bc','posterior_cov_clr','richness','validation_bc']].agg(['mean','std','count'])
        summary.columns=['_'.join(c) for c in summary.columns]
        summary.to_csv(OUT/'beta_all_priors_summary.csv')
        # The original bounded grid is shared by all three priors. Report its
        # coverage separately from the extra Gaussian-only adaptive rounds.
        manifest=ROOT/'experiments/beta_prior_sweep_runs.tsv'
        plan=list(csv.DictReader(manifest.open(),delimiter='\t'))
        common={r['schedule_arm'] for r in plan if r['family']=='ltn'}
        for seed,g in d[d.family=='ltn'].groupby('seed'):
            assert g.validation_ids_sha1.nunique()==1,'Prior comparisons use different validation rows'
        comparisons=[];coverage={}
        for prior in ['gaussian','mog10','dirichlet']:
            group=d[(d.family=='ltn')&(d.prior==prior)&d.schedule_arm.isin(common)]
            ranked=[]
            for arm,g in group.groupby('schedule_arm'):
                if len(g)!=5 or g.seed.nunique()!=5:continue
                ranked.append(dict(prior=prior,arm=arm,n_seeds=5,validation_bc=float(g.validation_bc.mean()),
                    test_prior_bc=float(g.bc.mean()),test_prior_cov_clr=float(g.cov_clr.mean()),
                    posterior_bc=float(g.posterior_bc.mean())))
            ranked.sort(key=lambda r:(r['validation_bc'],r['arm']))
            for rank,r in enumerate(ranked,1):
                r.update(validation_rank=rank,grid_complete=len(ranked)==len(common));comparisons.append(r)
            coverage[prior]=dict(ltn_schedules_planned=len(common),ltn_cases_planned=5*len(common),
                                 ltn_cases_scored=len(group),complete_five_seed_schedules=len(ranked))
        pd.DataFrame(comparisons).to_csv(OUT/'beta_matched_prior_comparison.csv',index=False)
        atomic_json(OUT/'beta_matched_prior_coverage.json',coverage)
    return d


#: Reconstruction may grow to this multiple of the beta=1 baseline's (validation rows).
RECON_LIMIT=1.5


def select(d,allow_partial=False):
    expected=[r for r in beta_cases() if r['family']=='ltn' and r['prior']=='gaussian']
    gaussian=d[(d.family=='ltn')&(d.prior=='gaussian')]
    if len(gaussian)!=len(expected) and not allow_partial:
        raise RuntimeError(f'Validation selection pending: {len(gaussian)}/{len(expected)} Gaussian LTN cases complete')
    for seed,group in gaussian.groupby('seed'):
        assert group.validation_ids_sha1.nunique()==1,'Candidate schedules have different validation rows'
    ranked=[]
    for arm,group in gaussian.groupby('schedule_arm'):
        if len(group)!=5 or group.seed.nunique()!=5:continue
        r=group.sort_values('seed').iloc[0].to_dict()
        ranked.append(dict(arm=arm,validation_bc=float(group.validation_bc.mean()),validation_bc_sd=float(group.validation_bc.std(ddof=1)),
            validation_recon_bc=float(group.validation_recon_bc.mean()),
            prior_bc=float(group.bc.mean()),cov_clr=float(group.cov_clr.mean()),posterior_bc=float(group.posterior_bc.mean()),
            start=float(r['start']),target=float(r['target']),hold_epochs=int(r['hold_epochs']),
            epochs_per_decade=int(r['epochs_per_decade']),beta_schedule=r['beta_schedule'],source_config=r.get('config')))
    ranked=sorted(ranked,key=lambda r:(r['validation_bc'],r['arm']));assert ranked
    base=next(r for r in ranked if r['arm']=='base')
    assert all(np.isfinite(r['validation_recon_bc']) for r in ranked),'validation reconstruction scores missing'
    limit=RECON_LIMIT*base['validation_recon_bc']
    for r in ranked:r['eligible']=r['validation_recon_bc']<=limit
    pd.DataFrame(ranked).to_csv(OUT/'beta_validation_ranking.csv',index=False)
    best=next(r for r in ranked if r['eligible'])
    if best['beta_schedule']=='anneal_down':
        label='$'+str(int(best['start']))+r'\to '+str(int(best['target']))+'$'+f' (hold {best["hold_epochs"]}; {best["epochs_per_decade"]} epochs/decade)'
    else:label=r'$\beta='+str(int(best['target']))+'$'
    selection=dict(best,selection_status='complete' if len(gaussian)==len(expected) else 'provisional',
        objective=f'Lowest five-seed mean prior Bray-Curtis energy on validation rows, among schedules whose validation reconstruction Bray-Curtis is at most {RECON_LIMIT}x the beta=1 baseline',
        recon_limit=float(limit),baseline_validation_recon_bc=base['validation_recon_bc'],
        schedule_label_tex=label,candidate_schedules=len(ranked),search_was_adaptive=True,
        limitation='Rounds were expanded after inspecting earlier results; the search is exploratory, not a preregistered test.',
        source_runs={str(int(r.seed)):r.run_dir for r in gaussian[gaussian.schedule_arm==best['arm']].itertuples()})
    atomic_json(OUT/'beta_selection.json',selection)
    return selection


def prepare_studies(selection):
    changed={'out_dir','epochs','beta','beta_schedule','beta_start','beta_hold_epochs','beta_ladder_epochs_per_decade'}
    rows=[]
    for seed in range(5):
        for study in STUDIES:
            base=json.loads((ROOT/f'configs/treevae/hsingle/cmd/s{seed}__hs_{study}_ltn_mlpdec.json').read_text())
            cfg={k:v for k,v in base.items() if not k.startswith('_')}
            cfg.update(epochs=3000,beta=selection['target'],beta_schedule=selection['beta_schedule'])
            if selection['beta_schedule']=='anneal_down':
                cfg.update(beta_start=selection['start'],beta_hold_epochs=selection['hold_epochs'],
                           beta_ladder_epochs_per_decade=selection['epochs_per_decade'])
            elif selection['beta_schedule']=='log_ladder':cfg['beta_ladder_epochs_per_decade']=100
            run=f'outputs/hsingle_selected_beta/s{seed}/{study}/hs_{study}_ltn_{selection["arm"]}'
            config=f'configs/treevae/hsingle_selected_beta/s{seed}__hs_{study}_ltn_{selection["arm"]}.json'
            # Reuse Claude's completed fit only when every substantive config
            # field agrees, including the learning-rate epoch cap.
            canonical=lambda c:{k:v for k,v in c.items() if not k.startswith('_') and k not in ['out_dir','beta_schedule']}
            for p in (ROOT/'configs/treevae/hsingle_beta').glob(f's{seed}__hs_{study}_ltn_*.json'):
                old=json.loads(p.read_text())
                old_schedule=old.get('beta_schedule','linear')
                if canonical(old)==canonical(cfg) and old_schedule==cfg['beta_schedule'] and (ROOT/old['out_dir']/'best_model.pt').exists():
                    run=old['out_dir'];config=str(p.relative_to(ROOT));break
            cfg['out_dir']=run
            if config.startswith('configs/treevae/hsingle_selected_beta'):
                path=ROOT/config;path.parent.mkdir(parents=True,exist_ok=True)
                contents=json.dumps(cfg,indent=2)+'\n'
                if path.exists():assert path.read_text()==contents
                else:path.write_text(contents)
            same=lambda c:{k:v for k,v in c.items() if not k.startswith('_') and k not in changed}
            assert same(cfg)==same(base)
            rows.append(dict(study=study,seed=seed,run_dir=run,config=config,arm=selection['arm'],
                             reused=(ROOT/run/'best_model.pt').exists()))
    path=OUT/'selected_single_study_runs.tsv'
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');writer.writeheader();writer.writerows(rows)
    return rows


#: Gaussian rows shown in the thesis table: constant beta, start, hold, decay
#: speed and end value, so the table spans the whole searched range.
GAUSSIAN_ARMS=['base','beta1000_ladder','b100_to1_h300_d100','b1000_to1_h300_d100',
    'b1000_to1_h1000_d400','b1000_to1_h300_d800','b1000_to10_h1000_d400',
    'b1000_to20_h1000_d400','b1000_to50_h1000_d400']
#: MoG / Dirichlet rows: enough to show the prior leaves the beta pattern unchanged.
OTHER_PRIOR_ARMS=['base','b1000_to1_h300_d100']


def render(d,selection=None):
    from scipy.stats import t
    # Use the same four completed seeds for every displayed prior and schedule.
    seeds={0,1,2,3}
    def concise(values,digits=4):
        a=np.asarray(values,dtype=float)
        assert len(a)==4 and np.isfinite(a).all()
        half=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
        return f'{a.mean():.{digits}f}'+r' $\pm$ '+f'{half:.{digits}f}'
    assets=ROOT/'overleaf_upload/thesis/thesis_assets'
    rows=[];chosen=[]
    controls=['base','beta1000_ladder','b1000_to1_h300_d100','b1000_to100_h300_d100']
    for prior,label in [('gaussian','Learned Gaussian'),('mog10','MoG(10)'),('dirichlet','Learned Dirichlet')]:
        group=d[(d.prior==prior)&d.seed.isin(seeds)]
        reference=group[group.family=='dtm']
        if len(reference)==4:
            rows.append([label+' DTM',r'$\beta=1$','---',concise(reference.bc)+' / '+concise(reference.posterior_bc),
                         concise(reference.F_prop),concise(reference.richness,2)])
        ltn=group[group.family=='ltn']
        arms=list(GAUSSIAN_ARMS if prior=='gaussian' else OTHER_PRIOR_ARMS)
        if prior=='gaussian' and selection:arms += [selection['arm']]
        for arm in dict.fromkeys(arms):
            g=ltn[ltn.schedule_arm==arm]
            if set(g.seed)!=seeds or len(g)!=4:continue
            r=g.iloc[0]
            if r.beta_schedule=='anneal_down':
                schedule='$'+str(int(r.start))+r'\to '+str(int(r.target))+'$';rate=f'{int(r.hold_epochs)} / {int(r.epochs_per_decade)}'
            else:schedule=r'$\beta='+str(int(r.target))+'$';rate='---'
            if selection and prior=='gaussian' and arm==selection['arm']:schedule+=r'$^{\dagger}$'
            rows.append([label+' LTN',schedule,rate,concise(g.bc)+' / '+concise(g.posterior_bc),
                         concise(g.F_prop),concise(g.richness,2)])
            chosen.append(dict(prior=prior,arm=arm,seeds=sorted(seeds),run_dirs=g.sort_values('seed').run_dir.tolist()))
    caption=(r'Key neural LTN KL schedules, with neural DTM references at $\beta=1$, on the pooled healthy cohort. '
        r'Matched seeds 0--3: means $\pm$ 95\% $t$ confidence-interval half-widths; 137 taxa and 100,000 reads. '
        r'Paired BC entries are prior generation / posterior reconstruction. Covariance $F_p$ is the normalized off-diagonal Frobenius distance on proportions, for prior generation only. '
        r'Hold/decay gives initial hold epochs and epochs per decade. Descending schedules begin checkpoint selection at the terminal weight. LTN schedules use a 3,000-epoch cap; the reused Gaussian DTM reference retains its 600-epoch cap. '
        r'Other high-weight controls ramp upward. '
        r'The Gaussian prior is learned, rather than fixed isotropic; MoG has ten components and the learned Dirichlet has dimension 16. '
        r'$^{\dagger}$ marks the lowest pooled validation prior BC among the tested Gaussian schedules; the adaptive search is exploratory. '
        r'The baseline, high-weight control, and two descending schedules summarize the common trend.')
    header=r'Prior / decoder & KL schedule & Hold / decay & BC prior / post & Covariance $F_p$ & Richness RMSE \\'
    lines=[r'{\fontsize{7}{8.5}\selectfont',r'\setlength{\tabcolsep}{2pt}',
        r'\begin{longtable}{@{}lllrrr@{}}',r'\caption{'+caption+r'}\label{tab:higher-beta}\\',
        r'\toprule',header,r'\midrule',r'\endfirsthead',
        r'\multicolumn{6}{c}{\tablename\ \thetable\ continued} \\',
        r'\toprule',header,r'\midrule',r'\endhead',
        r'\midrule\multicolumn{6}{r}{\footnotesize continued} \\',r'\endfoot',
        r'\bottomrule',r'\endlastfoot']
    lines+=[' & '.join(row)+r' \\' for row in rows]
    lines += [r'\end{longtable}','}']
    path=assets/'higher_beta_results.tex';tmp=path.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(path)
    atomic_json(OUT/'beta_displayed_arms.json',chosen)
    return len(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--select',action='store_true');parser.add_argument('--render',action='store_true');args=parser.parse_args()
    data=collect();chosen=None
    if args.select:chosen=select(data);prepare_studies(chosen)
    elif (OUT/'beta_selection.json').exists():chosen=json.loads((OUT/'beta_selection.json').read_text())
    if args.render:print('Rendered',render(data,chosen),'key beta rows')

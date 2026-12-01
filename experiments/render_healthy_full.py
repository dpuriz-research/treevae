#!/usr/bin/env python
"""Collect the full-healthy comparison without rewriting existing thesis prose."""
from pathlib import Path
import csv,hashlib,json,math
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from render_overleaf_matrices import matrix,means,MEASURES

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'outputs/thesis_supplements/data'
MODEL={'dm_flat':'dm','dm_tree':'dtm','flat':'ln','tree':'ltn','pln':'pln','pln_tree':'plntree'}
ARMS=[(f,'neural_standard',label,'Neural; standard prior') for f,label in
      [('dm','DM'),('dtm','DTM'),('ln','LN'),('ltn','LTN'),('pln','PLN'),('plntree','PLN--Tree')]]+[
      ('ltn','neural_learned','LTN','Neural; learned prior'),
      ('ltn','nonneural_learned','LTN','No neural; learned prior')]
METRICS=[m for pair in MEASURES for m in pair[:2]]

def main():
    with (ROOT/'experiments/healthy_full_comparison.tsv').open() as f:
        plan=list(csv.DictReader(f,delimiter='\t'))
    assert len(plan)==40
    rows=[];sources=[];splits={}
    for r in plan:
        run=ROOT/r['run_dir'];cfg_path=ROOT/r['config'];payload=cfg_path.read_bytes();cfg=json.loads(payload)
        assert cfg['unconditional_sn'] and cfg['count_depth']==100000
        assert cfg['holdout']==dict(seed=int(r['seed']),test_frac=.3)
        record=dict(run_dir=r['run_dir'],config=r['config'],config_sha256=hashlib.sha256(payload).hexdigest(),
            family=MODEL[cfg['model']],arm=r['arm'],seed=int(r['seed']),cohort='healthy_nonnewborn',
            prior=cfg['u_prior'],decoder=cfg.get('decoder','mlp'),trained=(run/'best_model.pt').exists(),
            effective_latent_dim=cfg.get('_healthy_full',{}).get('effective_latent_dim',cfg['latent_dim']),
            score_suites_complete=False,**{m:np.nan for m in METRICS})
        split_path=run/'holdout_split.json';complete=[]
        if split_path.exists():
            split=json.loads(split_path.read_text())
            assert split['n_rows']==7433 and len(split['n_test_per_batch'])==36
            previous=splits.setdefault(record['seed'],split['test_ids_sha1'])
            assert previous==split['test_ids_sha1'],'Healthy arms use different held-out identities'
            record.update(split_hash=previous,n_rows=7433,n_eval_rows=split['n_test'],n_studies=36)
            for suite in ['paper','cov','mmd']:
                path=run/f'metrics_{suite}_test.json';valid=False
                if path.exists():
                    try:score_bytes=path.read_bytes();score=json.loads(score_bytes)
                    except (OSError,json.JSONDecodeError):score=None
                    if score is not None:
                        assert score['eval_split']=='test' and score['n_eval_rows']==split['n_test']
                        assert score['train_seed']==score['holdout_seed']==record['seed']
                        assert score['tail_temp']==1.0 and score['eval_seed']==0
                        if suite=='cov':assert score['K']==137
                        for key,value in score.items():
                            if key.startswith(('gen_','gt_','acc_','phe_','batch_retained_')) and isinstance(value,(float,int)) and math.isfinite(value):
                                record[key.replace('_richness_sq','_richness_mse')]=value
                        for prefix in ['gen','gt']:
                            if prefix+'_richness_sq' in score:
                                assert math.isclose(score[prefix+'_richness_rmse']**2,score[prefix+'_richness_sq'],rel_tol=1e-9)
                        sources.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(score_bytes).hexdigest()))
                        valid=True
                complete.append(valid)
            record['score_suites_complete']=all(complete)
        rows.append(record)
    df=pd.DataFrame(rows);df.to_csv(DATA/'healthy_full_per_seed.csv',index=False)
    metric_columns=[c for c in df if c.startswith(('gen_','gt_','acc_','phe_','batch_retained_'))]
    summary=df.groupby(['family','arm'])[metric_columns].agg(['mean','std','count'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(DATA/'healthy_full_summary.csv',index=False)
    table_rows=[]
    for family,arm,name,shown in ARMS:
        g=df[(df.family==family)&(df.arm==arm)]
        table_rows.append(([name,shown],[means(g)],'all models'))
    matrix('new_healthy_unconditional.tex','Unconditional models on the full healthy cohort.',
        r'Full healthy non-newborn cMD cohort: 7,433 samples, 36 studies and 137 taxa, '
        r'100,000 reads and five within-study 70/30 split/training seeds. '
        r'All models are unconditional. Six standard-prior neural references reuse completed fits. '
        r'The additional LTN pair shares a learned diagonal Gaussian prior and GL $\lambda=1$ output covariance; '
        r'the neural model has 16 latent coordinates and the nonneural model 136. '
        r'Only the latter needs no neural network during generation; both retain a neural fitting encoder. '
        r'Incomplete groups are dashes.',
        'tab:new-healthy-unconditional',['Decoder','Generation / prior'],['Healthy (36 studies)'],
        table_rows,lambda labels:'all')
    matches=df[df.arm=='neural_learned'].merge(df[df.arm=='nonneural_learned'],on='seed',suffixes=('_neural','_nonneural'))
    contrasts=[]
    for metric in METRICS:
        valid=matches[matches.score_suites_complete_neural & matches.score_suites_complete_nonneural]
        delta=valid[metric+'_nonneural']-valid[metric+'_neural']
        positive=(valid[metric+'_neural']>0)&(valid[metric+'_nonneural']>=0)
        relative=100*(valid.loc[positive,metric+'_nonneural']/valid.loc[positive,metric+'_neural']-1)
        contrasts.append(dict(metric=metric,n_pairs=len(delta),
            delta_nonneural_minus_neural=delta.mean() if len(delta)==5 else np.nan,
            ci95_halfwidth=2.776445105*delta.std(ddof=1)/np.sqrt(5) if len(delta)==5 else np.nan,
            n_positive_pairs=len(relative),mean_percent_change=relative.mean() if len(relative)==5 else np.nan,
            percent_ci95_halfwidth=2.776445105*relative.std(ddof=1)/np.sqrt(5) if len(relative)==5 else np.nan))
    pd.DataFrame(contrasts).to_csv(DATA/'healthy_full_paired_contrasts.csv',index=False)
    new=df[df.arm!='neural_standard']
    status=dict(updated_utc=datetime.now(timezone.utc).isoformat(),cohort='healthy_nonnewborn',n_rows=7433,n_studies=36,n_taxa=137,
        expected_new_fits=10,new_fits_trained=int(new.trained.sum()),new_fits_scored=int(new.score_suites_complete.sum()),
        reused_reference_fits=30,benchmark_conditions=40,complete_conditions=int(df.score_suites_complete.sum()),
        all_scoring_complete=bool(df.score_suites_complete.all()),
        per_arm=[dict(family=f,arm=a,complete=int(g.score_suites_complete.sum()),expected=5) for (f,a),g in df.groupby(['family','arm'])])
    (DATA/'healthy_full_status.json').write_text(json.dumps(status,indent=2)+'\n')
    (DATA/'healthy_full_provenance.json').write_text(json.dumps(dict(sources=sources),indent=2)+'\n')
    matched_complete=bool(new.score_suites_complete.all())
    state=(f'{int(new.score_suites_complete.sum())}/10 new fits scored' if not matched_complete else 'all ten matched fits scored')
    text='\\newcommand{\\HealthyFitStatus}{'+state+'}\n'
    if matched_complete:
        percent=lambda metric:next(r['mean_percent_change'] for r in contrasts if r['metric']==metric)
        finding=f'Nonneural versus neural: BC {percent("gen_bray_curtis"):+.1f}\\%; richness MSE {percent("gen_richness_mse"):+.1f}\\%; CLR {percent("gen_mmd2_clr"):+.1f}\\%; covariance {percent("gen_cov_offdiag"):+.1f}\\%.'
    else:finding='Matched learned-prior neural/nonneural results are pending.'
    text+='\\newcommand{\\HealthyComparisonFinding}{'+finding.replace('²',r'$^2$')+'}\n'
    (ROOT/'presentation_assets/healthy_full_status.tex').write_text(text)
    print(f'Full healthy comparison: {status["new_fits_trained"]}/10 new fits trained; {status["new_fits_scored"]}/10 scored; references 30/30.',flush=True)

if __name__=='__main__':main()

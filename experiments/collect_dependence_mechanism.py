#!/usr/bin/env python
"""Collect completed diagnostic checkpoints without mixing preliminary vintages."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent;DATA=ROOT/'outputs/thesis_supplements/data'
plan=list(csv.DictReader((ROOT/'experiments/dependence_mechanism_runs.tsv').open(),delimiter='\t'))
records=[];components=[];diagnostics=[];sources=[];done=0
for row in plan:
    folder=ROOT/'outputs/dependence_mechanism'/f's{row["seed"]}'/f'{row["family"]}_study{row["study"]}_{row["decoder"]}'
    source=folder/'summary_v2.json'
    if not source.exists():continue
    d=json.loads(source.read_text());assert d['score_version']==2 and d['n_batches_scored']==36
    assert all(d[k]==row[k] for k in ['family','study','decoder','seed','run_dir'])
    lead={k:row[k] for k in ['family','study','decoder','seed']};lead['seed']=int(lead['seed'])
    frame=pd.read_csv(folder/'per_batch_v2.csv')
    assert frame.groupby('mode').batch.nunique().eq(36).all()
    assert frame.mmd_clr_v.ge(-1e-10).all() and frame.mmd_clr_mean_matched.ge(-1e-10).all()
    assert np.isfinite(frame.select_dtypes(include='number')).all().all()
    for area,subset in [('all36',frame),('largest8',frame[frame.large_study])]:
        for mode,group in subset.groupby('mode'):
            rec=dict(**lead,area=area,mode=mode)
            rec.update(group.select_dtypes(include='number').drop(columns=['batch']).mean().to_dict())
            records.append(rec)
    comp=pd.read_csv(folder/'covariance_components_v2.csv');assert comp.batch.nunique()==8
    components.append(dict(**lead,**comp.select_dtypes(include='number').drop(columns=['batch']).mean().to_dict()))
    diagnostics.append(dict(**lead,**d['diagnostics']))
    for p in [source,folder/'per_batch_v2.csv',folder/'covariance_components_v2.csv']:
        sources.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    done+=1
df=pd.DataFrame(records)
if len(df):
    df.to_csv(DATA/'dependence_mechanism_per_seed.csv',index=False)
    metrics=[k for k in df.select_dtypes(include='number') if k!='seed']
    summary=df.groupby(['family','study','decoder','area','mode'])[metrics].agg(['mean','std','count'])
    summary.columns=['_'.join(k) for k in summary.columns];summary.reset_index().to_csv(DATA/'dependence_mechanism_summary.csv',index=False)
    pd.DataFrame(components).to_csv(DATA/'dependence_components_per_seed.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(DATA/'dependence_fit_diagnostics.csv',index=False)
classic=[];classic_diagnostics=[];classical_seeds=[]
for seed in range(5):
    folder=ROOT/f'outputs/classical_references/s{seed}';source=folder/'summary.json'
    if not source.exists():continue
    d=json.loads(source.read_text());assert d['seed']==seed and d['n_batches']==36 and not d['latent_variable'] and d['neural_parameters']==0
    frame=pd.read_csv(folder/'per_batch.csv');assert frame.groupby(['family','study']).batch.nunique().eq(36).all()
    for (fam,study),g in frame.groupby(['family','study']):
        classic.append(dict(seed=seed,family=fam,study=study,**g.select_dtypes(include='number').drop(columns=['batch']).mean().to_dict()))
    fit=pd.read_csv(folder/'fit_diagnostics.csv');fit['seed']=seed;classic_diagnostics.append(fit)
    for p in [source,folder/'per_batch.csv',folder/'fit_diagnostics.csv']:
        sources.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    classical_seeds.append(seed)
if classic:
    pd.DataFrame(classic).to_csv(DATA/'classical_references_per_seed.csv',index=False)
    pd.concat(classic_diagnostics,ignore_index=True).to_csv(DATA/'classical_fit_diagnostics.csv',index=False)
status=dict(checkpoints_expected=60,checkpoints_complete=done,classical_seeds_complete=classical_seeds,
    classical_seeds_expected=5,diagnostic_version=2,posthoc=True,official_scores_unchanged=True,
    mean_matching='Test-informed CLR translation; V-statistic, not a fitted generator.',
    rank_diagnostic='Equal empirical coordinate marginals, randomized ties; descriptive V-statistic, no p-value.',
    aggregate_sources='Training pool only; no held-out inputs encoded.',
    covariance_ablation='LTN residual prior: diagonal covariance with original marginal variances.',
    uncertainty='Five training/split seeds; per-study scores equally weighted.')
(DATA/'dependence_mechanism_status.json').write_text(json.dumps(status,indent=2)+'\n')
(DATA/'dependence_mechanism_provenance.json').write_text(json.dumps(dict(sources=sources),indent=2)+'\n')
print(status,flush=True)

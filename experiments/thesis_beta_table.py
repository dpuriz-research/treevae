"""One beta-results table, with matched neural DTM references and prior arms."""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'outputs/beta_prior_sweep'


def extend(gaussian, require=False):
    from run_beta_schedule_sweep import PROTOCOL, posterior_F
    d = gaussian.copy()
    if 'posterior_F' not in d:
        d['posterior_F'] = [posterior_F(pd.read_csv(ROOT/r.run_dir/'metrics_covd_posterior.csv')) for r in d.itertuples()]
    if 'start' not in d: d['start'] = np.nan
    if 'target' not in d: d['target'] = np.nan
    if 'epochs_per_decade' not in d: d['epochs_per_decade'] = np.nan
    historical = d.arm == 'anneal1000'
    d.loc[historical, ['start','target','epochs_per_decade']] = [1000,1,100]
    d['prior'] = 'gaussian'; d['family'] = 'ltn'; d['schedule_arm'] = d.arm
    manifest = ROOT/'experiments/beta_prior_sweep_runs.tsv'
    if not manifest.exists():
        if require: raise RuntimeError('Missing beta-prior manifest')
        return d
    plan = list(csv.DictReader(manifest.open(), delimiter='\t'))
    records, missing = [], []
    for row in plan:
        path = OUT/'_scores'/f'{row["arm"]}_s{row["seed"]}.json'
        if not path.exists(): missing.append(str(path.relative_to(ROOT))); continue
        score = json.loads(path.read_text())
        assert score['protocol'] == PROTOCOL and score['run_dir'] == row['run_dir']
        assert score['prior'] == row['prior'] and score['family'] == row['family']
        records.append(score)
    OUT.mkdir(exist_ok=True)
    (OUT/'coverage.json').write_text(json.dumps(dict(expected_cases=155, scored_cases=len(records), missing=missing), indent=2)+'\n')
    if missing and require:
        raise RuntimeError(f'{len(records)}/155 prior cases scored; existing results table retained')
    if missing:
        # Publish the Gaussian DTM reference as soon as its five seeds finish,
        # without publishing an incomplete multi-prior experiment.
        records = [r for r in records if r['family'] == 'dtm' and r['prior'] == 'gaussian']
        if len(records) != 5: records = []
    if records:
        d = pd.concat([d, pd.DataFrame(records)], ignore_index=True, sort=False)
    d.to_csv(OUT/'combined_per_seed.csv', index=False)
    return d


def render(d):
    path = ROOT/'overleaf_upload/thesis/thesis_assets/higher_beta_results.tex'
    priors = {'gaussian':'Gaussian', 'mog10':'MoG(10)', 'dirichlet':'Dirichlet'}
    rows = []
    controls = ['base','beta10_ladder','beta100_ladder','beta1000_ladder']
    for prior, label in priors.items():
        group = d[d.prior == prior]
        if group.empty: continue
        reference = group[group.family == 'dtm']
        def add(g, model, schedule, speed):
            assert len(g) == 5 and g.seed.nunique() == 5
            val = lambda k: f'{g[k].mean():.4f} $\\pm$ {2.776445105*g[k].std(ddof=1)/np.sqrt(5):.4f}'
            rows.append([label+' '+model, schedule, speed]+[val(k) for k in ['bc','F','posterior_bc','posterior_F']])
        if len(reference): add(reference, 'DTM', r'$\beta=1$ (reference)', '---')
        ltn = group[group.family == 'ltn']
        for arm in controls:
            g = ltn[ltn.schedule_arm == arm]
            if len(g): add(g, 'LTN', r'$\beta='+str({'base':1,'beta10_ladder':10,'beta100_ladder':100,'beta1000_ladder':1000}[arm])+'$', '---')
        other = ltn[~ltn.schedule_arm.isin(controls)]
        for arm in other[other.seed == 0].sort_values(['target','start','epochs_per_decade']).schedule_arm:
            g = other[other.schedule_arm == arm]; r = g.iloc[0]
            schedule = '$'+f'{int(r.start):,}'.replace(',',r'{,}')+r'\to '+str(int(r.target))+'$'
            add(g, 'LTN', schedule, str(int(r.epochs_per_decade)))
    caption = (r'Neural LTN $\beta$ schedules with $\beta=1$ neural DTM references on the pooled healthy cohort '
        r'(36 studies, 137 taxa, 100,000 reads, 16 latent coordinates). Five-seed means with 95\% $t$ half-widths; only completed comparisons are shown. '
        r'Descending schedules hold the initial weight for 300 epochs, then decay exponentially at the stated rate; selection begins at the terminal weight, with a 3,000-epoch cap. '
        r'Other high-weight controls ramp upward. Gaussian and MoG(10) priors are learned; Dirichlet also changes the posterior family. '
        r'Prior BC uses 500 draws/study; posterior BC uses 10 draws/row (cap 300). Both $F$ columns use the methods definition, normalized within each seed.')
    header = r'Prior / likelihood & KL schedule & Epochs/decade & Prior BC & Prior $F$ & Posterior BC & Posterior $F$'
    lines = [r'{\fontsize{7}{8.5}\selectfont', r'\setlength{\tabcolsep}{2pt}',
             r'\begin{longtable}{@{}lllrrrr@{}}', r'\caption{'+caption+r'}\label{tab:higher-beta}\\',
             r'\toprule', header+r' \\', r'\midrule', r'\endfirsthead',
             r'\multicolumn{7}{c}{\tablename\ \thetable\ continued} \\',
             r'\toprule', header+r' \\', r'\midrule', r'\endhead',
             r'\midrule\multicolumn{7}{r}{\footnotesize continued} \\', r'\endfoot',
             r'\bottomrule', r'\endlastfoot']
    lines += [' & '.join(row)+r' \\' for row in rows]
    lines += [r'\end{longtable}', '}']
    path.write_text('\n'.join(lines)+'\n')
    return len(rows)

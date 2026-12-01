#!/usr/bin/env python
"""Document an available-results snapshot without claiming running sweeps are done."""
from __future__ import annotations
import csv,json,re
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from thesis_editorial import enabled as prose_todo_mode

ROOT=Path(__file__).resolve().parent.parent
DEST=ROOT/'overleaf_upload/thesis';DATA=ROOT/'outputs/thesis_supplements/data'
CUTS=[0.,1e-6,1e-5,1e-4,1e-3,1e-2]
JOBS={'1e-6':62581116,'1e-5':62581120,'1e-4':62581121,'1e-3':62581167,'1e-2':62581168}


def coverage_snapshot(manifest,experiment,name,lookup):
    with (ROOT/'experiments'/manifest).open() as f:
        rows=list(csv.DictReader((l for l in f if not l.startswith('#')),delimiter='\t'))
    records=[]
    for r in rows:
        for c in CUTS:
            condition='baseline' if c==0 else f'_T0_c{c:g}'
            found=lookup.get((experiment,r['run_dir'],condition),{})
            records.append(dict(run_dir=r['run_dir'],policy=r['arm'],seed=int(r['seed']),
                probability_cutoff=c,**{s:bool(found.get(s,False)) for s in ['paper','cov','mmd']}))
    frame=pd.DataFrame(records);frame.to_csv(DATA/name,index=False)
    return frame


def main():
    now=datetime.now(timezone.utc).isoformat()
    df=pd.read_csv(DATA/'new_results_per_seed.csv',dtype={'count_depth':str},low_memory=False)
    cov=pd.read_csv(DATA/'new_results_coverage.csv').fillna(False)
    lookup={(r['experiment'],r['run_dir'],r['condition']):r for r in cov.to_dict('records')}
    hi=coverage_snapshot('depth_hi_runs.tsv','depth_hi','depth_probability_coverage.csv',lookup)
    root=coverage_snapshot('root_probability_runs.tsv','depth_rerun','root_probability_coverage.csv',lookup)
    shared=dict(updated_utc=now,probability_cutoffs=CUTS,seeds=list(range(5)),
        decoders=['DM','DTM','LN','LTN','PLN','PLN-Tree'],
        operation='p_k < c -> exactly zero, then normalize; retain largest entries if all are below c',
        cutoff_independent_of_depth=True,training_or_checkpoints_modified=False,
        evaluation_modes=['prior generation','posterior reconstruction'],
        source_score_suites=['paper','cov','mmd'],
        status='Complete cells reported; incomplete cells are dashes. Coverage is the validated collector snapshot.')
    hi_done=int(hi[['paper','cov','mmd']].all(axis=1).sum())
    root_done=int(root[['paper','cov','mmd']].all(axis=1).sum())
    for name,extra in [
        ('depth_probability_design.json',dict(nominal_training_depths=[1000000,10000000,50000000,100000000],
            trained_checkpoints=480,scoring_conditions=2880,complete_scoring_conditions=hi_done,
            scoring_jobs=[62570845,62570846,62570849,62571142,62581122],
            all_scoring_complete=hi_done==2880,nominal_read_control_retained=True)),
        ('root_probability_design.json',dict(source_settings=404,depth_policies=['nreads','nreads1k','pois_batch'],
            scaled_observed_depth='min(R, ((R/1000)^4 + 10000^4)^(1/4))',
            poisson_training='scaled observed counts',trained_checkpoints=6060,scoring_conditions=36360,
            complete_scoring_conditions=root_done,scoring_jobs=JOBS,all_scoring_complete=root_done==36360))]:
        (DATA/name).write_text(json.dumps(shared|extra,indent=2)+'\n')

    # The author has replaced the added narrative with TODOs and edited the
    # package notes. Continue collecting coverage without restoring old prose.
    if prose_todo_mode():return

    points=pd.read_csv(ROOT/'presentation_assets/data/best_fixed_depth.csv')
    if 'displayed' in points:points=points[points.displayed]
    best=points.sort_values('mse').iloc[0]
    depth={'N1m':'1M','N10m':'10M','N50m':'50M','N100m':'100M'}[best.depth]
    cutoff='no cutoff' if best.cutoff==0 else '$c=10^{'+str(round(np.log10(best.cutoff)))+'}$'
    if not prose_todo_mode():
      (DEST/'thesis_assets/fixed_depth_candidate.tex').write_text(
        f'Among completed LTN fixed-depth combinations, {depth} reads with {cutoff}\n'
        f'has the smallest mean prior richness MSE across the four cohorts: {best.mse:.1f},\n'
        f'with separately averaged RMSE {best.rmse:.2f}. This is an exploratory ranking of\n'
        'test means within the high fixed-depth grid, rather than an optimum over\n'
        'all depth policies or all evaluation measures.\n')
      p=DEST/'thesis_assets/root_count_thresholds.tex';text=p.read_text()
      text=re.sub(r'Among completed LTN fixed-depth combinations,.*?all depth policies or all evaluation measures\.\n',
                r'\\input{thesis_assets/fixed_depth_candidate.tex}\n',text,flags=re.S)
      p.write_text(text)
    prov=json.loads((DATA/'new_results_provenance.json').read_text())
    nfiles=prov['score_files'];complete=int(df.score_suites_complete.sum())
    ncontrast=len(pd.read_csv(DATA/'new_results_paired_contrasts.csv'))
    (DEST/'README.md').write_text(f'''# Thesis and presentation update

Snapshot: {now}. Set `thesis.tex` as the main document, using pdfLaTeX and BibTeX.
The project includes its figures, tables, bibliography, score supplements and slide source.
Set `presentation.tex` as the main document to build the presentation instead.

## Available results and running sweeps

Twelve new result tables use the original shaded cohort columns, stacked metrics,
booktabs and gray row separators. Every printed cell requires five seeds and all
scoring suites. **Dashes mean incomplete coverage; they are not zero scores.**
The no-study-map covariance pilot uses its separate three-seed protocol.

- Unconditional generation: 120 fits; decoder-free: 385; zero output residual: 105.
- Direct compositions: the same 105 zero-residual checkpoints rescored.
- Phylogenetic versus shuffled-tip LTN: 40 fits.
- No-study-map covariance pilot: 135 fits across all 45 settings.
- Expanded baseline depth sensitivity: 8,080 fits, 404 source settings under four policies.
- Matched fixed-100k/scaled LTN audit: 40 prior evaluations.
- High fixed-depth thresholds: 480 checkpoints, 4 depths × 6 cutoff settings ×
  6 decoders × 4 cohorts × 5 seeds; **{hi_done:,}/2,880 complete conditions**.
- Full observed/scaled/batch-wide-Poisson threshold extension: 404 settings ×
  3 policies × 5 seeds × 6 cutoff settings;
  **{root_done:,}/36,360 complete conditions** on 6,060 fitted checkpoints.

Cutoffs are fixed probabilities: no cutoff, 10^-6, 10^-5, 10^-4, 10^-3 and 10^-2.
Probabilities below the cutoff are set to zero and survivors renormalized before
count sampling. The largest entries survive if all would otherwise be removed.
Training and real targets are unchanged. Scaled observed uses R/1000 with the
existing smooth 10,000-read floor; batch-wide Poisson is fitted on scaled data.
The earlier nominal-read thresholds remain a separate appendix control.

The main root-count tables retain all decoder/depth-policy/cutoff/cohort axes,
both evaluation modes and both richness scales. The full 404-setting extension
is retained in CSV; the printed policy table pins its stated root-comparison
specifications. Tables fill as complete five-seed cells become available.
Refresh jobs are scheduled after the scoring arrays finish; running and failed
cells stay dashed until all required scores validate.

## Richness and validation

New generation tables report **MSE (squared taxa) and RMSE (taxa)**. They are
computed per replicate and averaged separately. Averaged RMSE is not squared to
invent MSE. Prior richness compares study means; posterior richness compares
sample-specific replicates. The covariance-only pilot did not score richness.

This snapshot contains {len(df):,} available run/scoring-condition records,
{complete:,} with all suites complete, from {nfiles:,} validated main-sweep score
files, plus 135 covariance-pilot files. Partial records remain in the CSV with
explicit coverage flags and per-metric counts; they do not enter printed cells.
Checks cover seeds, splits, test-row counts, metric versions, per-replicate
MSE/RMSE identities, source hashes and table aggregation. The final report is
`thesis_assets/data/package_validation.json`.

All supplied numbers in the 58 original table source files, original captions,
abstract and original prose are preserved verbatim. The older supplied snapshot
passes 300 internal checks. **Original DSI score files remain unavailable:**
those older fits were not independently reproduced, and exact legacy MSE is
unavailable in 24 table files. Original RMSE remains. Missing inputs are the
original per-seed `metrics_paper_test*.json` (or aggregates with squared-error
means and seed counts); covariance/MMD source files enable the other checks.

Only 12 inactive table bodies were removed from the main source, and an inactive
historical appendix was extracted verbatim. The complete original is archived
in `source_archive/thesis_before_results_update.txt`; the repository backup is
`outputs/_audit/overleaf_before_update_20261107/`. Added findings and protocol
notes are separate inputs. Exact comparison verifies original prose preservation.

## Supplements and reproduction

- `thesis_assets/data/new_results_per_seed.csv`: every available configuration,
  seed, generation/reconstruction/predictability score and completeness flag.
- `new_results_summary.csv`: per-configuration means, SDs and per-metric counts.
- `new_results_paired_contrasts.csv`: {ncontrast:,} matched metric comparisons;
  descriptive five-pair intervals, unadjusted for multiple comparisons.
- `new_results_coverage.csv` and `new_results_provenance.json`: suites and source hashes.
- `depth_probability_coverage.csv`, `root_probability_coverage.csv` and their
  design JSONs: complete planned grids, including missing conditions.
- `depth_probability_overview.csv`: only fully scored family/cutoff aggregates.
- `noz_mini_*.csv`, `noz_mini_validation.json`: all three-seed covariance-pilot results.
- `ltn_matched_depth_per_seed.csv`: the single-threaded audit with shared bandwidths.
- `source_preservation_audit.json`, `existing_results_validation.json`: source/legacy checks.
- `presentation_assets/data/`: plotting data, provenance, and the current main-slide count and timing plan.
- `SESSION_REQUEST_AUDIT.md`: request-by-request evidence and remaining limits.

Paths above without a directory prefix are under `thesis_assets/data/`.
In the repository, `experiments/refresh_research_artifacts.sh` collects validated
available scores, rebuilds tables and plots, compiles thesis/slides, checks the
package, and refreshes both ZIPs. It uses a shared lock for concurrent triggers.
`experiments/validate_overleaf_package.py --allow-pending --archive` checks this
snapshot. Omit `--allow-pending` only after all sweeps finish.

Older test-selected configuration rankings and the current best-combination
ranking are exploratory. Each depth policy evaluates its own resampled targets;
cross-policy scores do not identify biological optimality. Biological correction
and a model with neither latent variables nor neural fitting are not established.
''')
    p=DEST/'SESSION_REQUEST_AUDIT.md';s=p.read_text()
    replacements={
        '# Session request audit — November 7, 2026':'# Session request audit — updated November 2026',
        "This file maps the session's substantive requests to the finished artifacts.":"This file maps the session's substantive requests to completed artifacts and explicitly pending sweeps.",
        'Baseline and available threshold conditions total 12,585 per-run records from 37,675 source score JSON files.':f'The current validated snapshot has {len(df):,} available run/scoring-condition records from {nfiles:,} main-sweep JSON files; incomplete records are excluded from printed cells.',
        'No jobs were queued or running at the final queue check.':'The full fixed-probability extensions are running. Their job IDs and snapshot coverage are recorded in the two probability-design JSONs; incomplete cells are dashes.',
        'The old partial-coverage snapshot is superseded by the complete coverage CSV.':'Coverage CSVs explicitly include pending conditions in the current extension.',
        '4 depths × 5 cutoff settings × 6 likelihoods':'4 depths × 6 cutoff settings × 6 decoders',
        'Fixed cutoffs are 10^-5, 10^-4, 10^-3 and 10^-2, plus no cutoff: 2,400 scored conditions on 480 trained checkpoints.':'Fixed cutoffs are 10^-6, 10^-5, 10^-4, 10^-3 and 10^-2, plus no cutoff: 2,880 planned conditions on 480 checkpoints. The policy extension adds observed/scaled/batch-wide Poisson across all 404 settings: 36,360 planned conditions.',
        'All eleven new tables':'All twelve new tables',
        'Eleven new tables':'Twelve new tables',
        'The ten new generation tables':'The eleven new generation tables'}
    for a,b in replacements.items():s=s.replace(a,b)
    s=re.sub(r'The current validated snapshot has [\d,]+ available run/scoring-condition records from [\d,]+ main-sweep JSON files',
        f'The current validated snapshot has {len(df):,} available run/scoring-condition records from {nfiles:,} main-sweep JSON files',s)
    if '| Update research presentation |' not in s:
        marker='| Remove logs from the main directory |'
        rows=('| Update research presentation | Seventeen main slides plus mathematical/detail backups: quick EDA, hierarchy/loss, evaluation/splits/seeds, original sweeps, then recent controls and depth/cutoff results. Figures use saved tables or validated scores; references and plot data are included. Decoder terminology is used throughout the deck. |\n'
              '| Update available thesis tables and dash running cells | `new_threshold.tex` and `new_root_probability.tex` show every requested axis. Every printed cell requires all five seeds and all suites; partial records remain flagged in CSV. Refreshes rebuild the package after scoring arrays finish. |\n')
        s=s.replace(marker,rows+marker)
    p.write_text(s)
    print(f'Snapshot documented: high {hi_done}/2880; policy {root_done}/36360; complete records {complete}/{len(df)}',flush=True)


if __name__=='__main__':main()

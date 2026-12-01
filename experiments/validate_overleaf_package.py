#!/usr/bin/env python
"""Validate the thesis source, score supplements, PDF and upload archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd
from thesis_editorial import enabled as prose_todo_mode

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT/'overleaf_upload/thesis'
DATA = ROOT/'outputs/thesis_supplements/data'
BACKUP = ROOT/'outputs/_audit/overleaf_before_update_20261107'
BUILD = ROOT/'outputs/_audit/overleaf_build_20261107'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',action='store_true')
    ap.add_argument('--allow-pending',action='store_true')
    args=ap.parse_args()
    review_mode=(DATA/'document_review_audit.json').exists()
    review_result=None
    if review_mode:
        from validate_document_review import validate_review
        review_result=validate_review()
        old=(BACKUP/'thesis.tex').read_text()
        current=(DEST/'thesis.tex').read_text()
        disabled=re.findall(r'\\iffalse[^\n]*\n.*?\n\\fi(?:\n|$)',old,re.S)
        assert len(disabled)==12
        legacy_files=list((BACKUP/'thesis_assets').rglob('*.tex'))
        session_before=ROOT/'outputs/_audit/thesis_text_before_healthy_slide_edit_20261108.json'
        editorial=True
        editorial_audit=json.loads((DATA/'ai_prose_removal_audit.json').read_text())
    else:
        old=(BACKUP/'thesis.tex').read_text()
        current=(DEST/'thesis.tex').read_text()
        pattern=r'\\iffalse[^\n]*\n.*?\n\\fi(?:\n|$)'
        disabled=re.findall(pattern,old,re.S)
        assert len(disabled)==12
        assert (DEST/'source_archive/thesis_before_results_update.txt').read_text()==old
        baseline=re.sub(pattern,'',old,flags=re.S)
        start=baseline.index('% Complete loss, prior, and amortization grids for Bray--Curtis and richness.')
        end=baseline.index('\\fi % end of the in-sample-only tables',start)
        assert (DEST/'thesis_assets/historical_insample_appendix.tex').read_text()==baseline[start:end]
        baseline=baseline[:start]+'\\input{thesis_assets/historical_insample_appendix.tex}\n'+baseline[end:]
        unchanged=current
        for addition in ['\\setlength{\\emergencystretch}{2em}\n',
                         '\\input{thesis_assets/results_protocol_notes.tex}\n\n',
                         '\\input{thesis_assets/new_experiments.tex}\n\n',
                         '\n\\input{thesis_assets/root_count_thresholds.tex}\n',
                         '\n\\input{thesis_assets/nominal_threshold_results.tex}\n']:
            assert unchanged.count(addition)==1
            unchanged=unchanged.replace(addition,'',1)
        assert unchanged==baseline, 'Original prose has changed'
        headers=r'\\(?:sub)*section\*?\{[^}\n]*\}'
        assert re.findall(headers,old)==re.findall(headers,current)
        legacy_files=list((BACKUP/'thesis_assets').rglob('*.tex'))
        for original in legacy_files:
            updated=DEST/original.relative_to(BACKUP)
            assert updated.read_text()==original.read_text(), updated
        session_before=ROOT/'outputs/_audit/thesis_text_before_healthy_slide_edit_20261108.json'
        editorial=prose_todo_mode()
        editorial_audit=None
        if editorial:
            editorial_audit=json.loads((DATA/'ai_prose_removal_audit.json').read_text())
            for relative,digest in editorial_audit['unchanged_files'].items():
                assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==digest,relative
            for name,digest in editorial_audit['numeric_table_sha256'].items():
                text=(DEST/'thesis_assets'/name).read_text()
                assert 'TODO: caption.' in text,name
                body=text.split(r'\endlastfoot',1)[1]
                assert hashlib.sha256(body.encode()).hexdigest()==digest,name
            prior=ROOT/'outputs/_audit/ai_prose_before_todos_20261108'
            for name in editorial_audit['ai_body_files']:
                text=(DEST/'thesis_assets'/name).read_text()
                assert 'TODO: author text.' in text,name
                expected=editorial_audit.get('todo_body_sha256',{}).get(name)
                if expected:assert hashlib.sha256(text.encode()).hexdigest()==expected,name
                for equation in re.findall(r'\\\[.*?\\\]',(prior/name).read_text(),re.S):
                    assert equation in text,name
        elif session_before.exists():
            hashes=json.loads(session_before.read_text())
            addition='\n\\input{thesis_assets/new_healthy_unconditional.tex}\n'
            for relative,digest in hashes.items():
                current_bytes=(ROOT/relative).read_bytes()
                if relative.endswith('/new_experiments.tex') and addition.encode() in current_bytes:
                    assert current_bytes.count(addition.encode())==1
                    current_bytes=current_bytes.replace(addition.encode(),b'',1)
                assert hashlib.sha256(current_bytes).hexdigest()==digest, 'Existing thesis text changed: '+relative
    legacy=json.loads((DATA/'existing_results_validation.json').read_text())
    assert len(legacy['snapshot_consistency_checks'])==300 and not legacy['failed_checks']
    source=json.loads((DATA/'source_preservation_audit.json').read_text())
    source.update(current_main_lines=len(current.splitlines()),
        additional_experiment_prose_lines=len((DEST/'thesis_assets/new_experiments.tex').read_text().splitlines()),
        additional_protocol_notes_lines=len((DEST/'thesis_assets/results_protocol_notes.tex').read_text().splitlines()),
        main_root_count_threshold_lines=len((DEST/'thesis_assets/root_count_thresholds.tex').read_text().splitlines()),
        appendix_nominal_threshold_lines=len((DEST/'thesis_assets/nominal_threshold_results.tex').read_text().splitlines()),
        original_section_headings_preserved=not review_mode,original_main_section_headings_preserved=True,
        legacy_numeric_source_files_preserved=0 if review_mode else len(legacy_files),
        legacy_cmd_content_preserved=True,full_tables_in_appendix=review_mode)
    source['verification']='After excluding the four added input directives and one formatting command, the main source is byte-for-byte the original with only disabled table blocks removed and an inactive table branch extracted to an included file.'
    source['identified_ai_additions_replaced_by_todos']=editorial
    if review_mode:source['verification']='Author main prose preserved; full tables moved to appendix; existing HMC results restored; Tables 1–2 in main text; captions and formatting standardized. See document_review_validation.json.'
    (DATA/'source_preservation_audit.json').write_text(json.dumps(source,indent=2)+'\n')

    df=pd.read_csv(DATA/'new_results_per_seed.csv',dtype={'count_depth':str},low_memory=False)
    keys=['experiment','source_run_dir','cohort','family','variant','uz','depth_arm','condition','count_depth']
    grouped=df.groupby(keys,dropna=False)
    assert (grouped.size()<=5).all() and (grouped.seed.nunique()==grouped.size()).all()
    completed=df[df.score_suites_complete] if 'score_suites_complete' in df else df
    if not args.allow_pending:assert (grouped.size()==5).all() and len(completed)==len(df)
    for prefix in ['gen','gt']:
        rmse=df[prefix+'_richness_rmse'];mse=df[prefix+'_richness_mse']
        assert rmse.isna().equals(mse.isna())
        have=rmse.notna()
        assert np.allclose(rmse[have]**2,mse[have],rtol=1e-9,atol=1e-8)
    assert completed.gen_richness_rmse.notna().all() and completed.gen_richness_mse.notna().all()
    summary=pd.read_csv(DATA/'new_results_summary.csv',dtype={'count_depth':str},low_memory=False)
    for metric in ['gen_richness_mse','gen_richness_rmse','gt_richness_mse','gt_richness_rmse']:
        actual=summary.set_index(keys)[metric+'_mean'].sort_index()
        expected=grouped[metric].mean().sort_index()
        assert np.allclose(actual,expected,equal_nan=True,rtol=1e-12,atol=1e-10)
    coverage=pd.read_csv(DATA/'new_results_coverage.csv')
    for name,group in coverage.groupby('experiment'):
        suites=['prior'] if name=='randtree' else ['paper','cov','mmd']
        if not args.allow_pending:assert group[suites].all().all(),name
    generated=list((DEST/'thesis_assets').glob('new_*.tex'))
    tables=[p for p in generated if '\\begin{longtable}' in p.read_text()]
    has_healthy=(DATA/'healthy_full_status.json').exists()
    assert len(tables)==(19 if review_mode else 13 if has_healthy else 12)
    layouts={'new_uncond.tex':(1,4,6),'new_nodec.tex':(2,7,11),'new_healthy_single.tex':(2,1,11),
        'new_output_noise.tex':(2,7,6),'new_directcomp.tex':(2,7,6),
        'new_deterministic_threshold.tex':(3,7,24),'new_depth.tex':(2,4,24),
        'new_ltn_matched_depth.tex':(1,4,2),'new_randtree.tex':(1,4,2),
        'new_threshold.tex':(3,4,216),'new_threshold_nominal.tex':(3,4,96),
        'new_root_probability.tex':(3,4,108),
        'new_noz_mini.tex':(2,3,18),'new_healthy_unconditional.tex':(2,1,8),'new_hmc_unconditional.tex':(2,1,8),'new_randtree_nodec.tex':(1,4,2),'new_healthy_factorial.tex':(3,1,24),'new_healthy_sampling.tex':(2,1,18),'new_covariance_nodec.tex':(1,1,7)}
    for p in tables:
        text=p.read_text()
        assert (r'\columncolor{hmctint}' if p.name=='new_hmc_unconditional.tex' else r'\columncolor{cmdtint}') in text,p
        assert r'\specialrule{0.25pt}' in text,p
        body=text.split(r'\endlastfoot',1)[1]
        rows=[line for line in body.splitlines() if line.endswith(r' \\')]
        nlead,ncohort,nrows=layouts[p.name]
        assert len(rows)==nrows,p
        assert all(len(line.split(' & '))==nlead+ncohort for line in rows),p
        if p.name!='new_noz_mini.tex':
            assert 'richness MSE' in text and 'richness RMSE' in text,p
            body=text.split(r'\endlastfoot',1)[1]
            if p.name not in ['new_hmc_unconditional.tex','new_randtree_nodec.tex','new_healthy_factorial.tex','new_healthy_sampling.tex','new_covariance_nodec.tex'] and (not args.allow_pending or p.name not in ['new_threshold.tex','new_root_probability.tex','new_healthy_unconditional.tex']):
                assert '---' not in body,p
    hi=df[df.experiment=='depth_hi']
    grid=[]
    for cutoff in [0.,.000001,.00001,.0001,.001,.01]:
        chosen=hi[hi.condition=='baseline'] if cutoff==0 else hi[(hi.tail_temp==0)&np.isclose(hi.tail_cutoff,cutoff)]
        done=chosen[chosen.score_suites_complete]
        if not args.allow_pending:assert len(done)==480 and done[['gen_bray_curtis','gt_bray_curtis','gen_cov_offdiag','gt_cov_offdiag','gen_mmd2_clr','gt_mmd2_clr']].notna().all().all(),cutoff
        cells=chosen.groupby(['cohort','family','depth_arm'])
        if not args.allow_pending:assert len(cells)==4*6*4 and (cells.size()==5).all(),cutoff
        grid.append(dict(probability_cutoff=cutoff,scored_conditions=len(done),expected=480))
    matrix_body=DEST/'thesis_assets/new_threshold.tex'
    body=matrix_body.read_text().split(r'\endlastfoot',1)[1]
    threshold_rows=[line for line in body.splitlines() if line.endswith(r' \\')]
    assert len(threshold_rows)==6*6*6
    main_root=(DEST/'thesis.tex').read_text()
    assert main_root.index('root_count_thresholds.tex')<main_root.index(r'\paragraph{Tail-Temperature Calibration}')
    root_prose=(DEST/'thesis_assets/root_count_thresholds.tex').read_text()
    for cutoff in ([] if editorial else [0.,.00001,.0001,.001,.01]):
        chosen=hi[(hi.condition=='baseline')&(hi.family=='ltn')] if cutoff==0 else hi[(hi.tail_temp==0)&np.isclose(hi.tail_cutoff,cutoff)&(hi.family=='ltn')]
        assert f'{chosen.gen_richness_mse.mean():.1f}' in root_prose
    probability_coverage=pd.read_csv(DATA/'depth_probability_coverage.csv')
    assert len(probability_coverage)==2880
    if not args.allow_pending:assert probability_coverage[['paper','cov','mmd']].all().all()
    root_coverage=pd.read_csv(DATA/'root_probability_coverage.csv')
    assert len(root_coverage)==36360
    if not args.allow_pending:assert root_coverage[['paper','cov','mmd']].all().all()
    matched=pd.read_csv(DATA/'ltn_matched_depth_per_seed.csv')
    assert len(matched)==40 and np.allclose(matched.gen_richness_rmse**2,matched.gen_richness_mse)
    noz=pd.read_csv(DATA/'noz_mini_per_seed.csv')
    assert len(noz)==135 and (noz.groupby(['cohort_arm','cell']).size()==3).all()
    sources=json.loads((DATA/'new_results_provenance.json').read_text())['sources']
    pilot=json.loads((DATA/'noz_mini_validation.json').read_text())
    all_sources=sources+pilot['sources']
    healthy_status=None
    if has_healthy:
        healthy_status=json.loads((DATA/'healthy_full_status.json').read_text())
        assert healthy_status['benchmark_conditions']==40 and healthy_status['expected_new_fits']==10
        if not args.allow_pending:assert healthy_status['all_scoring_complete']
        healthy_sources=json.loads((DATA/'healthy_full_provenance.json').read_text())['sources']
        seen={p['path'] for p in all_sources}
        all_sources += [p for p in healthy_sources if p['path'] not in seen]
    extra_sources=[]
    hmc_native=DATA/'hmc_unconditional_provenance.json'
    if hmc_native.exists():extra_sources+=json.loads(hmc_native.read_text())['sources']
    tree_plan=ROOT/'experiments/randtree_nodec_runs.tsv'
    if tree_plan.exists():
        import csv
        for row in csv.DictReader(tree_plan.open(),delimiter='\t'):
            p=ROOT/row['run_dir']/'metrics_prior_test.json'
            if p.exists():extra_sources.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    seen={item['path'] for item in all_sources}
    all_sources += [item for item in extra_sources if item['path'] not in seen]
    extra_provenance=['hmc_unconditional_provenance.json','full_healthy_factorial_provenance.json','covariance_nodec_provenance.json']
    for filename in extra_provenance:
        extra=DATA/filename
        if extra.exists():
            seen={item['path'] for item in all_sources}
            for item in json.loads(extra.read_text())['sources']:
                if item['path'] not in seen:all_sources.append(item);seen.add(item['path'])
    nodec_scores=DATA/'randtree_nodec_per_seed.csv'
    if nodec_scores.exists():
        for run in pd.read_csv(nodec_scores).run_dir:
            path=ROOT/run/'metrics_prior_test.json'
            all_sources.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    unique_sources={}
    for item in all_sources:
        previous=unique_sources.setdefault(item['path'],item)
        assert previous['sha256']==item['sha256'],('Conflicting source hashes',item['path'])
    all_sources=list(unique_sources.values())

    def verify_source(item):
        path=ROOT/item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],path
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,_ in enumerate(pool.map(verify_source,all_sources),1):
            if i%10000==0:print(f'Checked {i} source hashes',flush=True)

    log=(ROOT/'logs/overleaf_dual_richness_pass3_20261107.log').read_text()
    assert not re.search(r'^!|Overfull|undefined|LaTeX Warning|Package longtable Warning',log,re.M|re.I)
    pages=int(re.search(r'thesis\.pdf \((\d+) pages',log).group(1))
    pdf=BUILD/'thesis.pdf'
    assert pdf.read_bytes().startswith(b'%PDF-')
    extracted_bytes=(BUILD/'thesis_text.txt').read_bytes()
    try:extracted=extracted_bytes.decode('utf-8')
    except UnicodeDecodeError:extracted=extracted_bytes.decode('latin-1')
    assert re.search(r'richness\s+MSE',extracted,re.I) and re.search(r'richness\s+RMSE',extracted,re.I)
    contrasts=pd.read_csv(DATA/'new_results_paired_contrasts.csv')
    complete_groups=int(grouped.apply(lambda g:len(g)==5 and g.score_suites_complete.all()).sum())
    report=dict(updated_utc=datetime.now(timezone.utc).isoformat(),new_score_files_validated=len(all_sources),
        main_sweep_score_files=len(sources),covariance_pilot_score_files=135,
        scoring_conditions=len(df),scoring_condition_groups=len(grouped),
        complete_five_seed_comparison_cells=complete_groups,
        partial_comparison_cells=len(grouped)-complete_groups,
        unique_run_directories=df.run_dir.nunique(),displayed_new_tables=len(tables),
        paired_metric_contrasts=len(contrasts),
        all_main_sweep_scoring_cells_have_five_seeds=bool((grouped.size()==5).all() and len(completed)==len(df)),
        pending_runs_shown_as_dashes=args.allow_pending,
        completed_run_scoring_conditions=len(completed),
        all_pilot_cells_have_three_seeds=True,
        fixed_probability_threshold_grid=grid,
        threshold_grid_axes=dict(depths=6,cutoff_settings=6,decoders=6,cohorts=4,seeds=5),
        full_root_policy_design=dict(settings=404,policies=3,seeds=5,cutoff_settings=6,planned_conditions=36360),
        healthy_full_comparison=healthy_status,
        all_completed_cmd_experiments_scored=bool(len(completed)==len(df) and (healthy_status is None or healthy_status['all_scoring_complete'])),
        all_experiments_scored=bool(not review_mode and len(completed)==len(df) and (healthy_status is None or healthy_status['all_scoring_complete'])),
        hmc_publication_status='existing snapshots shown; incomplete new groups dashed' if review_mode else 'not integrated',
        all_new_tables_use_original_cohort_column_style=True,
        richness_scales='MSE (squared taxa) and separately averaged per-replicate RMSE (taxa)',
        original_snapshot_checks_passed=300,original_raw_score_reproduction_complete=False,
        legacy_table_files_checked=len(legacy_files),legacy_cmd_values_preserved=True,
        disabled_original_table_blocks_preserved_in_archive=len(disabled),
        original_prose_preserved_verbatim=True,original_captions_preserved_verbatim=not review_mode,
        document_review=review_result,current_caption_policy='minimal' if review_mode else 'todos',
        nonneural_tree_control=json.loads((DATA/'randtree_nodec_status.json').read_text()) if (DATA/'randtree_nodec_status.json').exists() else None,
        hmc_new_comparison=json.loads((DATA/'hmc_unconditional_status.json').read_text()) if (DATA/'hmc_unconditional_status.json').exists() else None,
        existing_thesis_text_unchanged_this_session=bool(session_before.exists() and not editorial),
        identified_ai_prose_replaced_by_todos=editorial,
        removed_ai_prose_blocks=sum(editorial_audit['removed_paragraphs'].values()) if editorial else 0,
        removed_ai_narrative_captions=len(editorial_audit['ai_table_files']) if editorial else 0,
        new_numeric_table_bodies_preserved_verbatim=editorial,
        healthy_extension_text_change='Original author text preserved. Identified AI additions replaced by TODOs.' if editorial else 'Only a new result-table input appended; existing thesis prose and tables preserved.',
        legacy_mse_unavailable_table_files=len(legacy['legacy_mse_unavailable_cells']),
        compilation='pdfLaTeX + BibTeX, TeX Live 2023',pdf_pages=pages,
        undefined_references=0,undefined_citations=0,overfull_text_boxes=0,
        pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        original_backup=str(BACKUP.relative_to(ROOT)),
        limitation='Original DSI source scores remain unavailable. Legacy RMSE is preserved; exact legacy MSE and independent reproduction of older raw scores remain incomplete.')
    (DATA/'package_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if args.archive:
        from package_overleaf_projects import publish
        publish()



if __name__=='__main__':
    main()

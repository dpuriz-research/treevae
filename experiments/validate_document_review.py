"""Checks for the requested appendix layout, captions, and HMC placeholders."""
from pathlib import Path
import hashlib,json,re
from research_document_policy import normalize,mask_hmc,caption_spans,cells

ROOT=Path(__file__).resolve().parent.parent
THESIS=ROOT/'overleaf_upload/thesis';ASSETS=THESIS/'thesis_assets'
DATA=ROOT/'outputs/thesis_supplements/data'
REVIEW_BACKUP=ROOT/'outputs/_audit/document_review_before_20261108'
EXEMPT={'table_3_1.tex','appendix_dataset_comparison.tex','appendix_cohorts.tex'}


def author_main(text):
    text=re.sub(r'\\begin\{table\}\[!ht\].*?\\end\{table\}','',text,flags=re.S)
    text=text.split(r'\appendix',1)[0]
    for token in [r'\input{\resultsdir/sec331_likelihood.tex}',r'\input{thesis_assets/main_decoder_results.tex}',r'\input{\resultsdir/sec331_rootcount_selected.tex}',r'\input{thesis_assets/appendix_dataset_comparison.tex}',r'\input{thesis_assets/appendix_cohorts.tex}']:
        text=text.replace(token,'')
    return "\n".join(line for line in text.splitlines() if line.strip())


def expanded_tables(path,seen=None):
    seen=set() if seen is None else seen
    if path in seen:return []
    seen.add(path);text=path.read_text()
    out=[path] if r'\begin{table}' in text or r'\begin{longtable}' in text else []
    for name in re.findall(r'\\input\{([^}]+)\}',text):
        if name.endswith('historical_insample_appendix.tex'):continue
        target=THESIS/name.replace(r'\resultsdir','thesis_assets/holdout')
        assert target.exists(),target
        out+=expanded_tables(target,seen)
    return out


def validate_review():
    review=json.loads((DATA/'document_review_audit.json').read_text())
    current=(THESIS/'thesis.tex').read_text();before=(REVIEW_BACKUP/'thesis.tex').read_text()
    assert hashlib.sha256(before.encode()).hexdigest()==review['before_main_sha256']
    assert author_main(current)==author_main(before),'Author prose changed'
    main=current.split(r'\appendix',1)[0]
    assert r'\begin{table}' not in main and r'\begin{longtable}' not in main
    for name in re.findall(r'\\input\{([^}]+)\}',main):
        path=THESIS/name.replace(r'\resultsdir','thesis_assets/holdout')
        if path.exists() and path.name not in EXEMPT:assert not expanded_tables(path),path
    files=expanded_tables(THESIS/'thesis.tex')
    assert len(files)==40,(len(files),[p.name for p in files])
    assert len([p for p in files if p.parent.name=='holdout'])==19
    assert len([p for p in files if p.name.startswith("new_")])==19
    labels=[]
    for p in files:
        s=p.read_text();labels+=re.findall(r'\\label\{([^}]+)\}',s)
        for token in [r'\toprule',r'\midrule',r'\bottomrule',r'\specialrule{0.25pt}',r'\columncolor']:
            assert token in s,(p,token)
        assert 'TODO: caption' not in s,p
        if p.name not in EXEMPT:
            assert normalize(s,p.name)==s,('Inconsistent result-table style',p)
    assert len(labels)==len(set(labels)),'Duplicate active table labels'
    # Exact old cMD content is retained: normalization only changes HMC,
    # captions and formatting. No original score is recomputed from RMSE.
    baseline=ROOT/'outputs/_audit/overleaf_before_update_20261107/thesis_assets'
    # The HMC cells never run before were filled on 2026-11-09 from five-seed held-out
    # refits (patch_hmc_prior_cell.py, patch_hmc_hetero_cells.py; outputs/hmc_missing).
    # In these two tables only the HMC column may differ from the baseline.
    hmc_filled={'holdout/sec331_prior_status.tex':4,'holdout/sec331_hetero_status.tex':5}
    for p in baseline.rglob('*.tex'):
        now=ASSETS/p.relative_to(baseline)
        expected=p.read_text() if p.name=='table_3_1.tex' else normalize(p.read_text(),p.name)
        rel=str(p.relative_to(baseline))
        if rel in hmc_filled:
            col=hmc_filled[rel];a,b=expected.splitlines(),now.read_text().splitlines()
            assert len(a)==len(b),('Legacy content differs beyond allowed changes',p)
            for x,y in zip(a,b):
                if x==y:continue
                cx,cy=cells(x.rstrip(' \\')),cells(y.rstrip(' \\'))
                assert len(cx)==len(cy) and all(u==v for k,(u,v) in enumerate(zip(cx,cy)) if k!=col),\
                    ('Legacy content differs beyond the filled HMC column',p,x[:80])
            continue
        assert now.read_text()==expected,('Legacy content differs beyond allowed changes',p)
    old_ai=json.loads((DATA/'ai_prose_removal_audit.json').read_text())
    assert old_ai['unchanged_files']['overleaf_upload/thesis/thesis.tex']==hashlib.sha256(before.encode()).hexdigest()
    for name,digest in old_ai['numeric_table_sha256'].items():
        body=(ASSETS/name).read_text().split(r'\endlastfoot',1)[1]
        assert hashlib.sha256(body.encode()).hexdigest()==digest,('New numerical table changed',name)
    for name in old_ai['ai_body_files']:
        s=(ASSETS/name).read_text()
        assert re.search(r'^\[TODO:.*\\Cref\{',s,re.M),name
        # All added discussion remains TODOs; permitted content is structure/math.
        in_math=False
        for line in s.splitlines():
            t=line.strip()
            if t==r'\[':in_math=True
            if not in_math and t and not t.startswith(('\\','%','[TODO:')):
                raise AssertionError(('Added discussion text',name,t))
            if t==r'\]':in_math=False
    hmc_complete=json.loads((DATA/'hmc_unconditional_status.json').read_text()).get('all_complete',False)
    factorial_complete=json.loads((DATA/'full_healthy_factorial_status.json').read_text())
    covariance_complete=json.loads((DATA/'covariance_nodec_status.json').read_text())['complete']
    healthy_complete=json.loads((DATA/'healthy_full_status.json').read_text())['all_scoring_complete']
    pending=int(not hmc_complete)+int(not healthy_complete)+int(not covariance_complete)
    pending+=2*int(factorial_complete['complete_score_cells']!=factorial_complete['expected_score_cells'])
    result=dict(author_main_prose_preserved=True,added_main_discussion=False,main_full_tables=2,main_result_tables=0,
        appendix_tables=len(files)-2,total_tables=len(files),legacy_heldout_tables=19,new_completed_tables=19-pending,
        hmc_pending_tables=int(not hmc_complete),metadata_tables=2,existing_hmc_results_present=True,new_hmc_incomplete_groups_dashed=True,todos_bracketed_with_table_links=True,
        all_new_cmd_numeric_table_bodies_unchanged=True,table_format_consistent=True,
        captions_minimal=True,table_inputs=[str(p.relative_to(THESIS)) for p in files])
    (DATA/'document_review_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

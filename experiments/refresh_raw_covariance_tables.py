#!/usr/bin/env python
"""Restore saved raw-composition covariance CIs, remove MMD and review marks."""
import json,re
from pathlib import Path
from research_document_policy import cells,caption_spans
from standardize_thesis_tables import explicit_ci,CI
ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT/'overleaf_upload/thesis'
ARCHIVE=ROOT/'outputs/_audit/thesis_structure_cleanup_20261110/before/thesis_assets/holdout'
AUDIT=ROOT/'outputs/_audit/session_request_audit_20261110'


def clean_caption(text,historical=False):
    for a,b,short,body in reversed(list(caption_spans(text))):
        body=re.sub(r'Covariance (?:entries .*?|is omitted.*?)\.(?:\s|$)','',body)
        body=re.sub(r'(?:\\textsuperscript\{\*\})?\s*marks provisional covariance scores.*?rescoring\.','',body)
        body=re.sub(r'Stars identify .*?scores\.','',body)
        body=body.replace(r'Gaussian-kernel MMD$^2$','raw-composition covariance').replace(r'CLR-MMD$^2$','raw-composition covariance')
        body=body.replace('Within paired cells, prior generation is above posterior reconstruction.','')
        if CI not in body:body+=' '+CI
        if historical:body+=' Saved five-seed results.'
        if historical:body+=r' Covariance is the saved raw-proportion distance $D_p$.'
        body=re.sub(r' +',' ',body).strip()
        text=text[:a]+r'\caption'+('['+short+']' if short else '')+'{'+body+'}'+text[b:]
    return text


def remove_mmd(text):
    lines=[];skip=False;column=None;ncols=0
    for line in text.splitlines():
        if r'\textit{' in line and r'\multicolumn' in line:
            if 'MMD' in line:skip=True;continue
            if any(t in line for t in ['Bray','Richness','covariance','Covariance']):skip=False
        if skip:
            if line.startswith((r'\end{longtable}',r'\bottomrule',r'\end{tabular}')):skip=False
            else:continue
        m=re.search(r'\\\\(?:\[[^]]*\])?\s*$',line)
        if m:
            row=cells(line[:m.start()])
            if row[0].strip()=='Model':
                found=[i for i,c in enumerate(row) if 'MMD' in c]
                if found:column=found[0];ncols=len(row)
            if column is not None and len(row)==ncols:
                row.pop(column);line=' & '.join(row)+' '+m.group().strip()
        lines.append(line)
    text='\n'.join(lines)+'\n'
    if column is not None:
        text=text.replace(' c c c c@{}',' c c c@{}')
        text=text.replace(r'\multicolumn{'+str(ncols)+'}',r'\multicolumn{'+str(ncols-1)+'}')
    return text


def main():
    AUDIT.mkdir(parents=True,exist_ok=True)
    allowed=json.loads((ROOT/'outputs/_audit/thesis_results_revision_20261110/retained_models.json').read_text())
    names=['sec331_likelihood.tex',*allowed]
    report=[]
    for name in dict.fromkeys(names):
        path=PROJECT/'thesis_assets/holdout'/name
        current=path.read_text()
        # A complete RCC publisher writes fresh covariance values. Never reset
        # such a result to an earlier uploaded snapshot.
        historical='RCC refits replace' not in current
        if historical:text=(ARCHIVE/name).read_text()
        else:text=current
        models=set(allowed.get(name,['DM','DTM','LN','LTN','PLN','PLN--Tree']))
        text='\n'.join(l for l in text.splitlines() if not ((m:=re.match(r'^(DM|DTM|LN|LTN|PLN|PLN--Tree)\s*&',l)) and m[1] not in models))+'\n'
        if name=='sec331_prior_status.tex':
            # A compact comparison of the three requested latent prior families.
            keep=('standard normal','mixture ($K=10$)','learned Dirichlet ($L=10$)',
                  'VampPrior ($K=100$)','Dirichlet Vamp ($K=100$)')
            text='\n'.join(l for l in text.splitlines() if not (re.match(r'^(DM|DTM|LTN)\s*&',l) and not any(k in l for k in keep)))+'\n'
            # Bold rankings from the larger sweep are not rankings of this subset.
            text=re.sub(r'\\best\{([^{}]*)\}',r'\1',text)
            rule=r'\arrayrulecolor{gray!28}\specialrule{0.25pt}{2.5pt}{2.5pt}\arrayrulecolor{black}'
            while rule+'\n'+rule in text:text=text.replace(rule+'\n'+rule,rule)
        text=remove_mmd(text)
        text=explicit_ci(text)
        text=text.replace(r'\textsuperscript{*}','')
        text=clean_caption(text,historical)
        # Stacked generation/reconstruction values keep wide tables legible.
        if name=='sec331_hetero_status.tex':
            lines=[]
            for l in text.splitlines():
                m=re.search(r'\\\\(?:\[[^]]*\])?\s*$',l)
                if m:
                    row=cells(l[:m.start()])
                    if len(row)==6 and row[0] in ['DTM','LN','LTN']:
                        for j in range(3,6):
                            if ' / ' in row[j] and r'\shortstack{' not in row[j]:
                                x,y=row[j].split(' / ',1);row[j]=r'\shortstack{'+x+r'\\ / '+y+'}'
                        l=' & '.join(row)+' '+m.group().strip()
                lines.append(l)
            text='\n'.join(lines)+'\n'
        path.write_text(text)
        assert 'MMD' not in text,name
        report.append(dict(file=str(path.relative_to(PROJECT)),source='saved uploaded five-seed snapshot' if historical else 'current complete RCC refits',
            covariance_space='raw relative abundances',covariance_estimator='saved plug-in Frobenius distance' if historical else 'within-seed normalized Frobenius distance',
            confidence_intervals='95% t half-widths',current_refit_coverage='not yet complete' if historical else 'complete',
            source_snapshot=str((ARCHIVE/name).relative_to(ROOT)) if historical else None))
    (AUDIT/'primary_table_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    # Only requested notation/figure sizing changes to the author source.
    path=PROJECT/'thesis.tex';text=path.read_text()
    text=text.replace(r'\newcommand{\pcov}[1]{#1\textsuperscript{*}}',r'\newcommand{\pcov}[1]{#1}')
    text=text.replace(r'\textsuperscript{*}','')
    text=text.replace(r', and Gaussian MMD$^2$', '')
    text=text.replace(r'width=\textwidth',r'width=0.85\textwidth')
    if r'\IfFileExists{thesis_assets/gibbs_vae_three_studies.tex}' in text:
        a=text.index(r'\IfFileExists{thesis_assets/gibbs_vae_three_studies.tex}')
        b=text.index(r'\FloatBarrier',a)
        text=text[:a]+r'\input{thesis_assets/gibbs_vae_three_studies.tex}'+'\n'+text[b:]
    path.write_text(text)
    path=PROJECT/'thesis_assets/main_decoder_results.tex'
    path.write_text(path.read_text().replace(r'width=\textwidth',r'width=0.85\textwidth'))
    print('Restored raw-composition covariance CIs in',len(report),'primary tables; MMD removed')


if __name__=='__main__':main()

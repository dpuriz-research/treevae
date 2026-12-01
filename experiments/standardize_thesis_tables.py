#!/usr/bin/env python
"""Apply the author's table conventions without rewriting authored arguments."""
import json,re,shutil
from decimal import Decimal
from pathlib import Path
from research_document_policy import cells,caption_spans
ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT/'overleaf_upload/thesis'
AUDIT=ROOT/'outputs/_audit/thesis_structure_cleanup_20261110'
OMISSION='Covariance is omitted pending complete debiased relative-abundance scores.'
CI=r'Means $\pm$ 95\% $t$ confidence-interval half-widths.'
NUMBER=r'-?\d+\.\d+'
CONCISE=re.compile(r'(?P<mean>\\best\{(?P<bold>'+NUMBER+r')\}|(?P<plain>'+NUMBER+r'))\((?P<width>\d+(?:\.\d+)?)\)')


def explicit_ci(text):
    def convert(m):
        number=m['bold'] or m['plain'];digits=len(number.split('.')[1]);width=m['width']
        if '.' not in width:width=f'{Decimal(width)*Decimal(10)**-digits:.{digits}f}'
        return m['mean']+r' $\pm$ '+width
    return CONCISE.sub(convert,text)


def caption(text,extra):
    for a,b,short,body in reversed(list(caption_spans(text))):
        body=re.sub(r'Covariance entries (?:in this retained legacy table|are provisional).*?rescoring\.','',body)
        body=re.sub(r'\\textsuperscript\{\*\} marks provisional covariance scores.*?rescoring\.','',body)
        body=body.replace('$F_p$ is normalized on raw proportions.','')
        body=body.replace(r'Lower BC and normalized raw-proportion $F_p$ are better; the last columns count studies favoring the VAE.',
                          'Lower BC is better; the last column counts studies favoring the VAE.')
        for item in extra:
            if item not in body:body+=' '+item
        body=re.sub(r' +',' ',body).strip()
        text=text[:a]+r'\caption'+('['+short+']' if short else '')+'{'+body+'}'+text[b:]
    return text


def strip_legacy_covariance(text,filename):
    # Legacy uploaded figures are plug-in distances. They cannot be relabelled
    # as U-statistics. Keep the original files in the audit archive.
    out=[];skip=False;indices=[];ncols=0;removed=0
    for line in text.splitlines():
        if r'\textit{' in line and r'\multicolumn' in line:
            if 'covariance distance' in line.lower():skip=True;removed+=1;continue
            if any(t in line for t in ['Bray','Richness','MMD']):skip=False
        if skip:continue
        match=re.search(r'\\\\(?:\[[^]]*\])?\s*$',line)
        if match:
            row=cells(line[:match.start()])
            if row[0].strip() in ['Model','Study']:
                indices=[i for i,c in enumerate(row) if ('Raw $D_p$' in c or 'Covariance $F_p$' in c or re.search(r'\$F(?:_p)?\$ (?:VAE|Bayes|wins)',c))]
                ncols=len(row)
            if indices and len(row)==ncols:
                if row[0].startswith(('$D_',r'\textit{floor}')):continue
                row=[c for i,c in enumerate(row) if i not in indices]
                line=' & '.join(row)+' '+match.group().strip();removed+=1
        if filename=='sec331_amort_status.tex' and re.match(r'^PLN--Tree\s*&',line):
            removed+=1;continue
        out.append(line)
    text='\n'.join(out)+'\n'
    if indices:
        text=text.replace(' c c c c@{}',' c c c@{}')
        text=text.replace(r'\begin{tabular}{llrrr}',r'\begin{tabular}{llrr}')
        text=text.replace(r'\begin{tabular}{lrrrrrr}',r'\begin{tabular}{lrrr}')
        text=text.replace(r'\multicolumn{'+str(ncols)+'}',r'\multicolumn{'+str(ncols-len(indices))+'}')
        # Covariance reference rows have no remaining statistic to display.
        text='\n'.join(l for l in text.splitlines() if not l.startswith(('$D_{',r'\textit{floor}')))+'\n'
    text=explicit_ci(text)
    if filename=='sec331_hetero_status.tex':
        lines=[]
        for line in text.splitlines():
            match=re.search(r'\\\\(?:\[[^]]*\])?\s*$',line)
            if match:
                row=cells(line[:match.start()])
                if len(row)==6 and row[0] in ['DTM','LN','LTN']:
                    for i in range(3,6):
                        if r'\shortstack{' not in row[i] and ' / ' in row[i]:
                            a,b=row[i].split(' / ',1)
                            row[i]=r'\shortstack{'+a+r'\\ / '+b+'}'
                    line=' & '.join(row)+' '+match.group().strip()
            lines.append(line)
        text='\n'.join(lines)+'\n'
        text=caption(text,['Within paired cells, prior generation is above posterior reconstruction.'])
    return caption(text,[OMISSION]+([CI] if filename.startswith('sec331_') else [])),removed


def backup(path):
    target=AUDIT/'before'/path.relative_to(PROJECT)
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():shutil.copy2(path,target)


def main():
    from refresh_raw_covariance_tables import main as refresh
    refresh()
    return
    changes=[]
    names=['sec331_likelihood.tex','sec331_conditioner_selected.tex','sec331_conditioner_grid.tex',
        'sec331_covariance_grid.tex','sec331_hetero_status.tex','sec331_temperature.tex',
        'sec331_loss_status.tex','sec331_prior_status.tex','sec331_amort_status.tex']
    for name in names:
        path=PROJECT/'thesis_assets/holdout'/name;backup(path)
        text,n=strip_legacy_covariance(path.read_text(),name);path.write_text(text)
        changes.append(dict(file=str(path.relative_to(PROJECT)),legacy_covariance_removed=True,removed_lines=n))
    for name in ['joint_vae_gibbs_comparison.tex','single_study_vae_bayes.tex']:
        path=PROJECT/'thesis_assets'/name;backup(path)
        text,n=strip_legacy_covariance(path.read_text(),name);path.write_text(text)
        changes.append(dict(file=str(path.relative_to(PROJECT)),legacy_covariance_removed=True,removed_lines=n))
    # Reporting notation only; the author's interpretation is left untouched.
    path=PROJECT/'thesis.tex';text=path.read_text()
    text=text.replace('parentheses give 95\\% $t$-interval half-widths in units of the last displayed digit, which the larger grids omit',
        r'$\pm$ gives 95\% $t$-interval half-widths, where available')
    path.write_text(text)
    (AUDIT/'table_consistency_changes.json').write_text(json.dumps(changes,indent=2)+'\n')
    policy=ROOT/'outputs/thesis_completion_20261110/presentation_policy.json'
    policy.write_text(json.dumps(dict(covariance_space='relative_abundances',prior_estimator='debiased squared error',
        covariance_scale='ratio of sums within seed',uncertainty='95% t CI half-width',notation='mean plus/minus',
        clr_covariance_display=False,legacy_plugin_covariance_display=False,author_argument_edits=False),indent=2)+'\n')
    print('Standardized',len(changes),'legacy tables; original files archived')


if __name__=='__main__':main()

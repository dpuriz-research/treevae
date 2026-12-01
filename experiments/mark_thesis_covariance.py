#!/usr/bin/env python
"""Mark existing raw-proportion covariance values without changing any scores."""
import json,re,shutil
from pathlib import Path
from research_document_policy import cells,caption_spans
from table_unstack import split_top
ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT/'overleaf_upload/thesis'
AUDIT=ROOT/'outputs/_audit/thesis_provisional_hyperparameters_20261110'
NOTE=r'\textsuperscript{*} marks provisional covariance scores computed on raw proportions $p$, pending CLR rescoring.'


def inputs(main):
    seen=set()
    def visit(path):
        if path in seen or not path.exists():return
        seen.add(path)
        text=path.read_text()
        text=re.sub(r'(?<!\\)%[^\n]*','',text)
        for name in re.findall(r'\\input\{([^}]+)\}',text):
            name=name.replace(r'\resultsdir','thesis_assets/holdout')
            if '\\' in name:continue
            child=PROJECT/name
            if not child.suffix:child=child.with_suffix('.tex')
            visit(child)
    visit(main)
    return sorted(seen)


def marked_cell(cell):
    if r'\pcov{' in cell:return cell,0
    stack=re.fullmatch(r'(\\shortstack(?:\[[^]]*\])?\{)(.*)\}',cell)
    if stack:
        body,n=marked_cell(stack[2]);return stack[1]+body+'}',n
    pieces=split_top(cell,'/')
    n=0
    for i,part in enumerate(pieces):
        part=part.strip()
        if re.search(r'\d+\.\d+',part):
            pieces[i]=r'\pcov{'+part+'}';n+=1
        else:pieces[i]=part
    return ' / '.join(pieces),n


def mark_table(text):
    # The author requested no provisional asterisks. Keep this compatibility
    # hook harmless for already queued publishers.
    return text,0,'none'
    if r'\begin{table}' not in text and r'\begin{longtable}' not in text:return text,0,'none'
    # CLR-MMD does not make a covariance score a CLR score.
    clr=bool(re.search(r'CLR (?:covariance|error)|scaled (?:debiased squared )?CLR|debiased (?:squared )?CLR',text))
    has_cov=bool(re.search(r'[Cc]ovariance|\$F\$ VAE|CLR error',text))
    if not has_cov:return text,0,'none'
    if clr:
        assert r'\pcov{' not in text,'CLR table unexpectedly has proportion-score markers'
        return text,0,'clr'
    raw='raw distances' in text or 'Raw covariance distance' in text or 'provisional raw-proportion distances' in text
    lines=[];columns=[];block=False;lead=1;marked=0
    for line in text.splitlines():
        if r'\textit{' in line and r'\multicolumn' in line:
            if re.search(r'[Cc]ovariance distance|[Cc]ovariance \$|Raw covariance',line):block=True
            elif re.search(r'Bray|Richness|MMD',line):block=False
        match=re.search(r'\\\\(?:\[[^]]*\])?\s*$',line)
        if match:
            row=cells(line[:match.start()]);header=row[0].strip() in ['Model','Study','Family','Prior / decoder','Prior / likelihood','Likelihood']
            if header:
                columns=[i for i,c in enumerate(row) if (
                    ('Covariance' in c and 'form' not in c) or
                    re.search(r'\$F(?:_p)?\$ (?:VAE|Bayes)',c)) and 'wins' not in c]
                cohort=next((i for i,c in enumerate(row) if i and re.fullmatch(r'(?:cMD--\d+|Disease|Healthy|HMC)',c)),None)
                if cohort is not None:lead=cohort
            elif not line.lstrip().startswith((r'\caption',r'\multicolumn',r'\rowcolor')):
                targets=range(lead,len(row)) if block else columns
                changed=False
                for index in targets:
                    if index>=len(row):continue
                    value,n=marked_cell(row[index])
                    if n:row[index]=value;marked+=n;changed=True
                if changed:line=' & '.join(row)+' '+match.group().strip()
        lines.append(line)
    result='\n'.join(lines)+('\n' if text.endswith('\n') else '')
    if marked or r'\pcov{' in result:
        if raw:
            result=result.replace('Covariance $F$',r'Raw $D_p$')
            result=result.replace(r'Raw covariance distance $D_{\rm cov}$',r'Raw covariance distance $D_p$')
            result=result.replace(r'Covariance entries in this retained legacy table are raw distances $D_{\rm cov}$; normalized-$F$ replacements are being recomputed on RCC.',
                r'Covariance entries are provisional raw-proportion distances $D_p$ pending CLR rescoring.')
        else:
            result=result.replace('Covariance $F$',r'Covariance $F_p$')
            result=result.replace('covariance $F$',r'raw-proportion covariance $F_p$')
            result=result.replace('normalized $F$',r'normalized raw-proportion $F_p$')
            result=result.replace('$F$ VAE',r'$F_p$ VAE').replace('$F$ Bayes',r'$F_p$ Bayes')
            result=result.replace('$F$ wins',r'$F_p$ wins').replace('$F$ VAE / Bayes',r'$F_p$ VAE / Bayes')
            result=result.replace('$F$ is normalized on proportions as in the methods.',r'$F_p$ is normalized on raw proportions.')
        if NOTE not in result and 'Stars identify provisional' not in result:
            for a,b,short,body in reversed(list(caption_spans(result))):
                cap=r'\caption'+('['+short+']' if short else '')+'{'+body+' '+NOTE+'}'
                result=result[:a]+cap+result[b:]
    # All numerical values, including intervals, must survive byte for byte.
    decimals=lambda s:re.findall(r'(?<![A-Za-z])[-+]?\d+\.\d+',s)
    assert decimals(text)==decimals(result),'Numeric values changed during annotation'
    return result,marked,'proportions'


def annotate_active():
    AUDIT.mkdir(parents=True,exist_ok=True);report=[]
    for path in inputs(PROJECT/'thesis.tex'):
        if path==PROJECT/'thesis.tex':continue
        original=path.read_text();updated,count,kind=mark_table(original)
        if updated!=original:
            backup=AUDIT/'before'/path.relative_to(PROJECT)
            backup.parent.mkdir(parents=True,exist_ok=True)
            if not backup.exists():shutil.copy2(path,backup)
            path.write_text(updated)
        if kind=='clr' or r'\pcov{' in updated:report.append(dict(file=str(path.relative_to(PROJECT)),space=kind,
            newly_marked=count,total_markers=updated.count(r'\pcov{')))
    (AUDIT/'covariance_annotations.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    report=annotate_active()
    print('Newly marked scores:',sum(r['newly_marked'] for r in report))
    print('Covariance tables:',len(report))

#!/usr/bin/env python
"""Validate legacy tables, retaining their RMSE alongside the new MSE results.

Original replicate scores are not locally available. Preserve other supplied
statistics and RMSE, cross-check duplicate/selected tables, and explain that
legacy MSE cannot be recovered by squaring a mean of roots. The original
upload is archived outside the upload folder before this script is used.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
BACKUP=ROOT/'outputs/_audit/overleaf_before_update_20261107'
DEST=ROOT/'overleaf_upload/thesis'
FAMILIES={'DM','DTM','LN','LTN','PLN','PLN--Tree'}
NUM=r'-?(?:\d+(?:\.\d*)?|\.\d+)'
ATOM=rf'(?:\\best\{{{NUM}\}}|{NUM})(?:\([^)]*\))?'
PAIR=re.compile(rf'({ATOM})\s*/\s*({ATOM})')


def number(s):
    s=re.sub(r'\\best\{([^{}]*)\}',r'\1',s)
    m=re.search(NUM,s)
    return float(m.group()) if m else None


def blocks(path, lead):
    result={}; metric=None
    for line in path.read_text().splitlines():
        if '\\textit{Bray--Curtis}' in line:metric='bc'
        elif '\\textit{Richness' in line:metric='richness_root'
        elif '\\textit{Off-diagonal' in line:metric='cov'
        elif '\\textit{Gaussian-kernel' in line:metric='mmd'
        elif '\\textit{Selected map}' in line:metric=None
        if metric and '&' in line and line.split('&')[0].strip() in FAMILIES:
            cells=line.split('&'); key=tuple(c.strip() for c in cells[:lead]); vals=[]
            for c in cells[lead:]:
                match=PAIR.search(c)
                vals.append(None if not match else tuple(number(v) for v in match.groups()))
            if len(vals)==5:result[(metric,key)]=vals
    return result


def validate_existing():
    folder=BACKUP/'thesis_assets/holdout'
    lik=blocks(folder/'sec331_likelihood.tex',1)
    cov=blocks(folder/'sec331_covariance_grid.tex',2)
    cond=blocks(folder/'sec331_conditioner_grid.tex',2)
    selected=blocks(folder/'sec331_conditioner_selected.tex',1)
    checks=[]
    for family in sorted(FAMILIES):
        for c in range(5):
            if family in {'DM','DTM'}:
                candidates=[('multi-head cross-attn.',cond['bc',(family,'multi-head cross-attn.')][c])]
                source=cond
            else:
                candidates=[(k[1],v[c]) for (m,k),v in cov.items() if m=='bc' and k[0]==family]
                source=cov
            best=min(p[0] for _,p in candidates if p)
            displayed=lik['bc',(family,)][c][0]
            checks.append(dict(check='likelihood covariance selection',family=family,cohort_index=c,
                               ok=abs(displayed-best)<=.0001001,displayed=displayed,minimum=best))
            chosen=[arm for arm,pair in candidates if pair and abs(pair[0]-displayed)<.000051]
            for metric in ['bc','richness_root','cov','mmd']:
                actual=lik[metric,(family,)][c]
                options=[source.get((metric,(family,arm)),[None]*5)[c] for arm in chosen]
                tol=.011 if metric=='richness_root' else .0001001
                ok=any(pair and all(abs(x-y)<=tol for x,y in zip(actual,pair)) for pair in options)
                checks.append(dict(check='likelihood row versus source grid',family=family,cohort_index=c,metric=metric,ok=ok))
            candidates=[(k[1],v[c]) for (m,k),v in cond.items() if m=='bc' and k[0]==family]
            displayed=selected['bc',(family,)][c][0]
            checks.append(dict(check='conditioner selection',family=family,cohort_index=c,
                               ok=abs(displayed-min(p[0] for _,p in candidates))<=.0001001))
            chosen=[arm for arm,pair in candidates if abs(pair[0]-displayed)<.000051]
            for metric in ['bc','richness_root','cov','mmd']:
                actual=selected[metric,(family,)][c]
                tol=.011 if metric=='richness_root' else .0001001
                ok=any(all(abs(x-y)<=tol for x,y in zip(actual,cond[metric,(family,arm)][c])) for arm in chosen)
                checks.append(dict(check='selected conditioner row versus grid',family=family,cohort_index=c,metric=metric,ok=ok))
    return checks


def shortstacks(text):
    edits=[]
    for match in re.finditer(r'\\shortstack(?:\[[^]]*\])?\{',text):
        start=match.end(); level=1;i=start
        while i<len(text) and level:
            if text[i]=='{' and (i==0 or text[i-1]!='\\'):level+=1
            elif text[i]=='}' and (i==0 or text[i-1]!='\\'):level-=1
            i+=1
        inner=text[start:i-1]; parts=inner.split('\\\\')
        # Standard four-measure cells: BC, richness, covariance, MMD.
        if len(parts)==4 and all(PAIR.search(p) for p in parts):
            parts[1]=PAIR.sub('--- / ---',parts[1]); edits.append((start,i-1,'\\\\'.join(parts)))
        elif len(parts)==2 and all(p.lstrip().startswith(('prior ','posterior ')) for p in parts):
            parts=[PAIR.sub(lambda m:m.group(1)+' / ---',p) for p in parts]
            edits.append((start,i-1,'\\\\'.join(parts)))
    for start,end,replacement in reversed(edits):text=text[:start]+replacement+text[end:]
    return text,len(edits)


def convert_table(text, name):
    text,n=shortstacks(text)
    in_rich=False; lines=[]; masked=n
    has_blocks='\\textit{Richness' in text
    mixed=(not has_blocks and n==0 and 'RMSE' in text and
           not any(x in name for x in ['_cov','_mmd','_h2']))
    for line in text.splitlines():
        if '\\textit{Richness' in line:in_rich=True
        elif '\\textit{' in line or '\\bottomrule' in line:in_rich=False
        if '&' in line and not line.lstrip().startswith(('\\caption','%')):
            if in_rich:
                line,count=PAIR.subn('--- / ---',line); masked+=count
            elif mixed:
                line,count=PAIR.subn(lambda m:m.group(1)+' / ---',line);masked+=count
        lines.append(line)
    text='\n'.join(lines)+'\n'
    text=text.replace('RMSE','MSE').replace('rmse','mse')
    text=text.replace('Richness MSE (taxa)','Richness MSE (taxa$^2$)')
    text=text.replace('richness MSE (taxa)','richness MSE (taxa$^2$)')
    if masked:
        text=('% MSE edition: legacy richness values withheld; original per-seed squared errors unavailable.\n'+text)
    return text,masked


def main():
    checks=validate_existing()
    missing={};preserved=[]
    for src in (BACKUP/'thesis_assets').rglob('*.tex'):
        relative=src.relative_to(BACKUP)
        original=src.read_text()
        # The previous MSE-only renderer identifies cells lacking squared errors.
        # Retain every supplied number and caption verbatim. The missing-MSE
        # explanation is separate from the author's original prose/captions.
        _,n=convert_table(original,src.name)
        text=original
        if n:
            missing[str(relative)]=n
        (DEST/relative).write_text(text)
        preserved.append(str(relative))
    report=dict(original_backup=str(BACKUP.relative_to(ROOT)),
        original_raw_scores_available=False,
        independent_validation='Original DSI hostname could not be resolved from RCC; raw old scores unavailable.',
        snapshot_consistency_checks=checks, failed_checks=[c for c in checks if not c['ok']],
        legacy_mse_unavailable_cells=missing,
        legacy_rmse_restored=True,
        all_legacy_numeric_content_preserved=True,
        all_legacy_captions_preserved_verbatim=True,
        legacy_tex_files_preserved=preserved,
        mse_conversion='New tables report per-seed MSE and RMSE separately. Original RMSE is restored verbatim; unavailable exact legacy MSE is not inferred from rounded means of roots.')
    target=ROOT/'outputs/thesis_supplements/data/existing_results_validation.json'
    target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(report,indent=2)+'\n')
    print(f'Existing snapshot: {sum(c["ok"] for c in checks)}/{len(checks)} internal consistency checks pass; '
          f'all {len(preserved)} legacy table files preserve every supplied number; '
          f'{len(missing)} files retain RMSE with exact legacy MSE unavailable')
    for c in report['failed_checks'][:20]:print(c)


if __name__=='__main__':main()

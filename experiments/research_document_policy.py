"""Minimal captions, consistent result rows, and author-requested HMC placeholders."""
from pathlib import Path
import re
from table_style import style_rows


def cells(line):
    """Split only top-level TeX alignment tabs, retaining nested short stacks."""
    out=[];start=0;depth=0
    for i,c in enumerate(line):
        if i and line[i-1]=='\\':continue
        if c=='{':depth+=1
        elif c=='}':depth-=1
        elif c=='&' and depth==0:out.append(line[start:i].strip());start=i+1
    out.append(line[start:].strip());return out


def mask_hmc(text):
    out=[];ncols=None;hmc=None;count=0
    for line in text.splitlines():
        match=re.search(r'\\\\(?:\[[^]]*\])?\s*$',line)
        if match:
            row=cells(line[:match.start()]);first=row[0].strip()
            header=next((i for i,c in enumerate(row) if re.fullmatch(r'HMC(?:\s+.*)?',c)),None)
            if header is not None and len(row)>2 and (first in ['Model','Likelihood','Decoder','Covariance','Family'] or ncols is None):
                ncols=len(row);hmc=header
            elif ncols and len(row)==ncols and first and not first.startswith((r'\multicolumn',r'\caption','%')):
                if row[hmc]!='---' and not row[hmc].startswith(r'\shortstack{--- / ---'):
                    count+=1;row[hmc]='---'
                line=' & '.join(row)+' '+match.group().strip()
        out.append(line)
    return '\n'.join(out)+('\n' if text.endswith('\n') else ''),count


def caption_spans(text):
    start=0
    while True:
        m=re.search(r'\\caption(?:\[([^\]]*)\])?\{',text[start:])
        if not m:return
        a=start+m.start();body_start=start+m.end();depth=1;i=body_start
        while depth and i<len(text):
            if text[i]=='{' and text[i-1]!='\\':depth+=1
            elif text[i]=='}' and text[i-1]!='\\':depth-=1
            i+=1
        assert depth==0
        yield a,i,m[1],text[body_start:i-1]
        start=i


def minimal_captions(text,name):
    from thesis_editorial import clean_caption
    if name.startswith('new_'):
        return clean_caption(text,name)
    changes=list(caption_spans(text))
    for a,b,short,body in reversed(changes):
        title=(short or body.split('.',1)[0]+'.').replace('Likelihood','Decoder').replace('likelihood','decoder')
        if name=='sec331_prior_status.tex':title='Latent-prior comparison.'
        detail=''

        replacement=r'\caption['+title+']{'+title+detail+'}'
        text=text[:a]+replacement+text[b:]
    return text


def normalize(text,name):
    if r'\begin{longtable}' not in text and r'\begin{table}' not in text:return text
    # Existing HMC snapshots are reportable; new unfinished experiments stay dashed.
    text=minimal_captions(text,name)
    text=style_rows(text)
    text=re.sub(r'\\setlength\{\\tabcolsep\}\{[^}]+\}',r'\\setlength{\\tabcolsep}{1.4pt}',text)
    text=re.sub(r'\\renewcommand\{\\arraystretch\}\{[^}]+\}',r'\\renewcommand{\\arraystretch}{1.08}',text)
    if r'\renewcommand{\arraystretch}' not in text:
        where=text.find(r'\begin{longtable}')
        if where>=0:text=text[:where]+r'\renewcommand{\arraystretch}{1.08}'+'\n'+text[where:]
    return text

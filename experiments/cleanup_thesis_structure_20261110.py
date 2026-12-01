#!/usr/bin/env python
"""Apply requested structural edits and remove review notes; preserve prose."""
import hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT/'overleaf_upload/thesis'
AUDIT=ROOT/'outputs/_audit/thesis_structure_cleanup_20261110'


def remove_notes(text):
    text=re.sub(r'% BEGIN AI NOTE DEFINITIONS.*?(?=\\begin\{document\})','',text,flags=re.S)
    text=re.sub(r'% BEGIN AI NOTE\s*\n.*?% END AI NOTE[^\n]*\n?','',text,flags=re.S)
    for name in ['ainote','bluetodo']:
        pattern=re.compile(r'\\'+name+r'\{')
        while True:
            m=pattern.search(text)
            if m is None:break
            depth=1;i=m.end()
            while depth:
                assert i<len(text),'Unbalanced note argument'
                if text[i]=='{' and text[i-1]!='\\':depth+=1
                elif text[i]=='}' and text[i-1]!='\\':depth-=1
                i+=1
            text=text[:m.start()]+text[i:]
    text=re.sub(r'(?m)^\\par\\noindent\s*\\par\s*$','',text)
    return text


def restructure(text):
    decoder=text.index(r'\subsection{Neural Decoding and Stochastic Sampling}')
    sampler=text.index(r'\subsection{Comparison with Single-Study Bayesian Samplers}')
    beta=text.index(r'\subsection{Higher KL Weights}')
    implementation=text.index(r'\subsection{Implementation Details}')
    comparison=text[sampler:beta].strip()
    text=text[:decoder]+r'\input{thesis_assets/higher_beta_results.tex}'+'\n'+r'\FloatBarrier'+'\n'+r'\clearpage'+'\n'+text[implementation:]
    heading=r'\subsubsection{Scaling the KL Penalty}'
    text=text.replace(heading,heading+'\n'+r'\label{sec:higher-beta}',1)
    text=text.replace(r'\appendix',r'\section{Discussion}'+'\n'+comparison+'\n'+r'\clearpage'+'\n'+r'\appendix',1)
    return text


def main():
    path=PROJECT/'thesis.tex';before=path.read_text()
    assert before==(AUDIT/'before/thesis.tex').read_text(),'Author source changed since backup'
    expected=restructure(remove_notes(before))
    assert r'\ainote' not in expected and r'\bluetodo' not in expected
    assert expected.count(r'\input{thesis_assets/higher_beta_results.tex}')==1
    path.write_text(expected)
    report=dict(author_prose_edits=0,review_notes_removed=True,
        removed_sections=['Neural Decoding and Stochastic Sampling','Higher KL Weights'],
        retained_beta_table_under='Scaling the KL Penalty',sampler_comparison_moved_to='Discussion',
        original_sha256=hashlib.sha256(before.encode()).hexdigest(),updated_sha256=hashlib.sha256(expected.encode()).hexdigest())
    (AUDIT/'structural_changes.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

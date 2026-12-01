#!/usr/bin/env python
"""Validate and copy the presentation into its independent upload project."""
from pathlib import Path
import hashlib,json,re,shutil,zipfile
from datetime import datetime,timezone
root=Path(__file__).resolve().parent.parent;dest=root/'overleaf_upload/presentation'
tex=(root/'thesis_presentation.tex').read_text()
active_tex=re.sub(r'\\iffalse.*?\\fi\b','',tex,flags=re.S)
main=active_tex.split(r'\appendix',1)[0]
nmain=main.count(r'\begin{frame}')
assert nmain >= 13, nmain
log=(root/'logs/presentation_build_current_pass2.log').read_text()
assert not re.search(r'^!|Overfull|undefined|LaTeX Warning|Package .* Warning',log,re.M|re.I), 'Presentation build warnings'
total=active_tex.count(r'\begin{frame}')
frames=re.findall(r'\\begin\{frame\}.*?\\end\{frame\}',active_tex,re.S)
assert r'\source{' not in tex, 'Bottom source lines must stay removed'
assert r'\citep{' in tex and r'\bibliography{' in tex, 'Missing paper-year citations or bibliography'

report=dict(updated_utc=datetime.now(timezone.utc).isoformat(),main_slides=nmain,appendix_slides=int(re.search(r'\((\d+) pages,',log).group(1))-nmain,
    template='Original thesis presentation: Beamer Madrid',citation_style='parenthetical author year, beside relevant content',bottom_notes='none',
    experimental_axes=json.loads((root/'presentation_assets/data/figure_provenance.json').read_text()).get('main_experimental_axes',[]),
    pages=int(re.search(r'\((\d+) pages,',log).group(1)),
    undefined_references=0,overfull_boxes=0,
    root_policy_sweep_complete=json.loads((root/'presentation_assets/data/figure_provenance.json').read_text())['root_sweep_complete'])
pdf=root/'outputs/_audit/thesis_presentation.pdf'
assert report['pages']>=total and pdf.read_bytes().startswith(b'%PDF-')
report['pdf_sha256']=hashlib.sha256(pdf.read_bytes()).hexdigest()
(root/'presentation_assets/data/presentation_validation.json').write_text(json.dumps(report,indent=2)+'\n')
covariance_note=('Covariance Fidelity includes the completed decoder-free LifeLinesDeep calibration and reference baselines.'
                 if re.search(r'\\begin\{frame\}(\[[^\]]*\])?\{Covariance Fidelity\}',main) else 'Covariance Fidelity is temporarily omitted.')
# Minutes per main slide, keyed by frame title (title page has none); others 1.25.
MINUTES={'':.5,'Motivation':1,'Challenges of Microbiome Data':1,'A Shared State, a Study Effect, and a Decoder':1.25,
         'Proposed Model':1.5,'Evaluation: Abundance and Joint Distribution':1.25,'Decoder Comparisons':2,
         'Study Conditioning and Neural Decoder':2,'Conclusions':1}
titles=[(m.group(1) or '').strip() for m in re.finditer(r'\\begin\{frame\}(?:\[[^\]]*\])?(?:\{([^}]*)\})?',main)]
durations=[MINUTES.get(t,1.25) for t in titles]
(root/'presentation_assets/README.md').write_text(f'Build presentation.tex with pdfLaTeX. Original Madrid template; short author-year citations beside relevant content, without bottom source lines. {nmain} main slides with Motivation wording/title from the thesis; about {sum(durations):g} minutes. Math/reference appendix slides follow. {covariance_note} An appendix slide explains the latent mixture retained in decoder-free DM. Available completed HMC results are included. Pending full-healthy comparisons use dashes until all five seeds are scored. Tree-shuffling results are excluded from the talk; complete results remain in the thesis. See data/talk_timing.json.\n')
timing=dict(main_slides=nmain,target_minutes=sum(durations),buffer_to_20_minutes=20-sum(durations),
    slides=[dict(number=i+1,minutes=t) for i,t in enumerate(durations)])
(root/'presentation_assets/data/talk_timing.json').write_text(json.dumps(timing,indent=2)+'\n')
for filename in ['thesis_presentation.tex','presentation.tex']:
    shutil.copy2(root/filename,dest/filename)
shutil.copytree(root/'presentation_assets',dest/'presentation_assets',dirs_exist_ok=True)
shutil.copy2(pdf,root/'thesis_presentation.pdf')
shutil.copy2(pdf,root/'presentation.pdf')
shutil.copy2(pdf,dest/'thesis_presentation.pdf')
shutil.copy2(root/'outputs/_audit/overleaf_build_20261107/thesis.pdf',root/'overleaf_upload/thesis/thesis.pdf')
print(json.dumps(report,indent=2),flush=True)

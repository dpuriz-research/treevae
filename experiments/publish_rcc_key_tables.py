#!/usr/bin/env python
"""Publish retained legacy tables only after their RCC restoration is complete."""
from pathlib import Path
import csv,json,re,shutil,subprocess,sys,os
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'experiments'))
from research_document_policy import normalize,caption_spans
AUDIT=ROOT/'outputs/_audit/thesis_results_revision_20261110'
ASSETS=ROOT/'overleaf_upload/thesis/thesis_assets'

def filter_models(text,allowed):
 lines=[];skip=False
 for line in text.splitlines():
  m=re.match(r'^(?:\\shortstack\[l\]\{)?(PLN--Tree|DTM|LTN|PLN|DM|LN)(?=[ &\\])',line)
  if m and m[1] not in allowed:skip=True;continue
  if skip and line.startswith(r'\arrayrulecolor'):skip=False;continue
  skip=False;lines.append(line)
 return '\n'.join(lines)+'\n'
def main():
 manifest=ROOT/'experiments/thesis_rcc_key_runs.tsv'
 with manifest.open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
 missing=[]
 for r in rows:
  run=ROOT/r['run_dir']
  for suite in ['paper','cov','mmd']:
   p=run/f'metrics_{suite}_test.json'
   if not p.exists():missing.append(str(p.relative_to(ROOT)))
   elif suite=='cov' and 'gen_cov_offdiag_normalized' not in json.loads(p.read_text()):missing.append(str(p.relative_to(ROOT))+': unnormalized')
 (AUDIT/'rcc_restore_coverage.json').write_text(json.dumps(dict(expected_fits=len(rows),missing=missing),indent=2)+'\n')
 if missing:raise SystemExit('RCC restoration incomplete; retained existing tables. Missing artifacts: '+str(len(missing)))
 subprocess.run([sys.executable,'experiments/holdout_aggregate.py','--manifest',str(manifest.relative_to(ROOT)),'--mean-root','outputs/thesis_rcc_restore/_mean','--out-dir','outputs/thesis_rcc_restore/_aggregate'],cwd=str(ROOT),check=True)
 rendered=AUDIT/'normalized_primary_tables'
 subprocess.run([sys.executable,'experiments/render_current_ch3_tables.py','--holdout','--score-root','outputs/thesis_rcc_restore/_mean','--out',str(rendered.relative_to(ROOT))],cwd=str(ROOT),check=True)
 allowed=json.loads((AUDIT/'retained_models.json').read_text());allowed['sec331_likelihood.tex']=['DM','DTM','LN','LTN','PLN','PLN--Tree']
 for name,models in allowed.items():
  p=rendered/name
  if not p.exists():raise RuntimeError('Missing rendered table: '+name)
  s=normalize(filter_models(p.read_text(),set(models)),name)
  span=list(caption_spans(s));assert len(span)==1
  a,b,short,body=span[0]
  s=s[:a]+r'\caption['+(short or body)+']{'+body+r' Covariance entries use normalized $F$ as defined in the methods: each seed is normalized before computing its mean and interval. RCC refits replace the unavailable DSI checkpoint results.}'+s[b:]
  from table_captions import apply as apply_captions  # author-approved captions by label
  (ASSETS/'holdout'/name).write_text(apply_captions(s))
 # Author prose and numerical claims are edited by the author.
 # Rebuild the current author draft; never regenerate its prose or outline.
 from standardize_thesis_tables import main as apply_conventions
 from render_current_uncertainty_tables import depth,runtime,single_study
 apply_conventions();depth();runtime();single_study()
 from mark_thesis_covariance import annotate_active
 annotate_active()
 build=AUDIT/'final_rcc_build';build.mkdir(exist_ok=True)
 tex=Path('/software/texlive-2023/bin/x86_64-linux/pdflatex')
 env=dict(os.environ);env['BIBINPUTS']=str(ASSETS.parent)+':';env['BSTINPUTS']=str(ASSETS.parent)+':'
 for i in range(7):
  with (build/f'pass{i}.stdout').open('w') as f:
   subprocess.run([str(tex),'-interaction=nonstopmode','-halt-on-error','-output-directory='+str(build),'thesis.tex'],cwd=str(ASSETS.parent),stdout=f,stderr=subprocess.STDOUT,check=True)
  if i==0:
   with (build/'bibtex.stdout').open('w') as f:
    subprocess.run([str(tex.parent/'bibtex'),'thesis'],cwd=str(build),env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  log=(build/'thesis.log').read_text()
  if i>=2 and not any(t in log for t in ['Label(s) may have changed','Rerun to get','Please rerun']):break
 assert not any(t in log for t in ['undefined references','undefined citations','LaTeX Error'])
 shutil.copy2(str(build/'thesis.pdf'),str(ASSETS.parent/'thesis.pdf'))
 print('Published retained RCC tables with normalized F and compiled the current author draft.')
if __name__=='__main__':main()

#!/usr/bin/env python
"""Collect the bounded beta sweep and update only its thesis results table."""
import argparse,csv,json,os,re,shutil,subprocess,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'experiments'))
from finalize_thesis_beta import collect as collect_complete, render as render_complete, select
from thesis_completion_data import OUT as COMPLETION, beta_cases
OUT=ROOT/'outputs/beta_schedules'
ASSETS=ROOT/'overleaf_upload/thesis/thesis_assets'

def tex_table(path,caption,label,cols,header,rows):
 lines=[r'\begin{table}[!ht]',r'\centering',r'\small',r'\setlength{\tabcolsep}{3pt}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\resizebox{\textwidth}{!}{%',r'\begin{tabular}{'+cols+'}',r'\toprule',header+r' \\',r'\midrule']
 lines+=[' & '.join(row)+r' \\' for row in rows]
 lines += [r'\bottomrule',r'\end{tabular}','}',r'\end{table}']
 temp=path.with_suffix('.tmp.'+str(os.getpid()));temp.write_text('\n'.join(lines)+'\n');temp.replace(path)

def collect():
 # All four Gaussian rounds and both requested richer priors share the same
 # canonical, scaled CLR metric. Historical raw-F files remain untouched.
 return collect_complete()

def render(d):
 selection_path=COMPLETION/'beta_selection.json'
 selection=json.loads(selection_path.read_text()) if selection_path.exists() else select(d)
 return render_complete(d,selection)

def build():
 from standardize_thesis_tables import main as apply_conventions
 from render_current_uncertainty_tables import depth,runtime,single_study
 apply_conventions();depth();runtime();single_study()
 from mark_thesis_covariance import annotate_active
 annotate_active()
 directory=OUT/'_build';directory.mkdir(exist_ok=True)
 project=ASSETS.parent;tex=Path('/software/texlive-2023/bin/x86_64-linux');env=dict(os.environ)
 env['BIBINPUTS']=str(project)+':';env['BSTINPUTS']=str(project)+':'
 for i in range(7):
  with (directory/f'pass{i}.stdout').open('w') as f:subprocess.run([str(tex/'pdflatex'),'-interaction=nonstopmode','-halt-on-error','-output-directory='+str(directory),'thesis.tex'],cwd=str(project),stdout=f,stderr=subprocess.STDOUT,check=True)
  if i==0:
   with (directory/'bibtex.stdout').open('w') as f:subprocess.run([str(tex/'bibtex'),'thesis'],cwd=str(directory),env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  log=(directory/'thesis.log').read_text()
  if i>=2 and not any(t in log for t in ['Label(s) may have changed','Please rerun','Rerun to get']):break
 assert not any(t in log for t in ['undefined references','undefined citations','LaTeX Error','Overfull \\hbox','Overfull \\vbox'])
 tmp=project/f'thesis.pdf.tmp.{os.getpid()}';shutil.copy2(directory/'thesis.pdf',tmp);tmp.replace(project/'thesis.pdf')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--build',action='store_true');ap.add_argument('--include-priors',action='store_true');a=ap.parse_args()
 d=collect()
 if a.include_priors and len(d)!=len(beta_cases()):
  raise SystemExit(f'{len(d)}/{len(beta_cases())} canonical cases scored; existing thesis table retained.')
 render(d)
 if a.build:build()
 print('Updated beta results table only; author prose unchanged.')
if __name__=='__main__':main()

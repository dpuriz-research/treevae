#!/usr/bin/env python
"""Render one checked training/test latent figure with a bounded process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'outputs/thesis_review_20261111'
if __name__ == '__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--task',type=int,required=True);ap.add_argument('--posterior-split',choices=['test','train'],default='test');a=ap.parse_args()
    case=json.loads((OUT/'figure_cases.json').read_text())[a.task]
    stem=case['stem'] + ('_training' if a.posterior_split=='train' else '')
    title=case['title'].replace('held-out','training') if a.posterior_split=='train' else case['title']
    subprocess.run([sys.executable,str(ROOT/'experiments/plot_latent_posterior_vs_prior.py'),
        '--models',f'DTM::{case["dtm"]};LTN::{case["ltn"]}',
        '--out-dir',str(OUT/'figures'),'--stem',stem,'--title',title,'--posterior-split',a.posterior_split],cwd=ROOT,check=True)

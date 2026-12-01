#!/usr/bin/env python
"""One matched-tree training and prior-only scoring task."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
rows = list(csv.DictReader(open('experiments/randtree_runs.tsv'), delimiter='\t'))
row = rows[int(os.environ.get('SLURM_ARRAY_TASK_ID', '0'))]
run = Path(row['run_dir'])
smoke = os.environ.get('RANDTREE_SMOKE') == '1'
if smoke:
    run = ROOT / 'outputs/_smoke_randtree' / Path(row['config']).stem
cmd = [sys.executable, 'experiments/train_treevae.py', '--config', row['config'], '--out-dir', str(run)]
if smoke:
    cmd += ['--epochs', '2']
if not (run / 'best_model.pt').exists():
    subprocess.run(cmd, check=True)
subprocess.run([sys.executable, 'experiments/score_randtree_prior.py', '--run-dir', str(run)], check=True)
print('RANDTREE TASK OK', flush=True)

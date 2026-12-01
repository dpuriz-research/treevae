#!/usr/bin/env python
"""Score existing full-healthy DM/DTM/LTN checkpoints; no refitting."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
rows=[r for r in csv.DictReader((ROOT/'experiments/full_healthy_factorial_runs.tsv').open(),delimiter='\t') if r['family'] in ('dm','dtm','ltn')]
assert len(rows)==60 and all((ROOT/r['run_dir']/'best_model.pt').exists() for r in rows)
with (ROOT/'experiments/dependence_mechanism_runs.tsv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
print('60 existing checkpoints: DM/DTM/LTN × study on/off × decoder on/off × five seeds.')

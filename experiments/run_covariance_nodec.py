#!/usr/bin/env python
"""Train and score one requested nonneural covariance calibration fit."""
import csv,json,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
os.chdir(ROOT)
rows=list(csv.DictReader((ROOT/'experiments/covariance_nodec_runs.tsv').open(),delimiter='\t'))
row=rows[int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))]
smoke=os.environ.get('COVARIANCE_NODEC_SMOKE')=='1'
run=ROOT/'outputs/_smoke_covariance_nodec'/Path(row['config']).stem if smoke else ROOT/row['run_dir']
if not (run/'best_model.pt').exists():
    command=[sys.executable,'experiments/train_treevae.py','--config',row['config'],'--out-dir',str(run)]
    if smoke:command+=['--epochs','2']
    subprocess.run(command,check=True)
score_env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
subprocess.run([sys.executable,'experiments/score_covariance_nodec.py','--run-dir',str(run)],env=score_env,check=True)
score=json.loads((run/'metrics_covariance_nodec.json').read_text())
assert score['train_seed']==int(row['seed']) and score['family']==row['family']
assert score['decoder']=='none' and score['neural_generation_parameters']==0
print('NONNEURAL COVARIANCE CALIBRATION OK',flush=True)

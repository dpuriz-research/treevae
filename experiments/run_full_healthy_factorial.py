#!/usr/bin/env python
import csv,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent.parent;os.chdir(root)
rows=list(csv.DictReader((root/'experiments/full_healthy_factorial_runs.tsv').open(),delimiter='\t'))
row=rows[int(os.environ['SLURM_ARRAY_TASK_ID'])];smoke=os.environ.get('FH_SMOKE')=='1'
run=root/'outputs/_smoke_full_healthy_factorial'/Path(row['config']).stem if smoke else root/row['run_dir']
if smoke or row['reused']=='false':
 if not (run/'best_model.pt').exists():
  cmd=[sys.executable,'experiments/train_treevae.py','--config',row['config'],'--out-dir',str(run)]
  if smoke:cmd+=['--epochs','2']
  subprocess.run(cmd,check=True)
cmd=[sys.executable,'experiments/score_full_healthy_factorial.py','--run-dir',str(run),'--family',row['family']]
if row['study']=='on' and row['decoder']=='neural':cmd+=['--sampling']
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
subprocess.run(cmd,check=True,env=env)
print('FULL HEALTHY FACTORIAL OK',flush=True)

#!/usr/bin/env python
import csv,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
os.chdir(ROOT)
rows=list(csv.DictReader((ROOT/'experiments/randtree_nodec_runs.tsv').open(),delimiter='\t'))
row=rows[int(os.environ.get('SLURM_ARRAY_TASK_ID','0'))];cfg=json.loads((ROOT/row['config']).read_text())
smoke=os.environ.get('RANDTREE_SMOKE')=='1'
run=ROOT/'outputs/_smoke_randtree_nodec'/Path(row['config']).stem if smoke else ROOT/row['run_dir']
if not (run/'best_model.pt').exists():
    cmd=[sys.executable,'experiments/train_treevae.py','--config',row['config'],'--out-dir',str(run)]
    if smoke:cmd+=['--epochs','2']
    subprocess.run(cmd,check=True)
# Single-thread scoring stabilizes CPU count sampling across repeated evaluations.
score_env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
subprocess.run([sys.executable,'experiments/score_randtree_prior.py','--run-dir',str(run)],env=score_env,check=True)
score=json.loads((run/'metrics_prior_test.json').read_text())
assert score['train_seed']==int(row['seed']) and score['cohort']==cfg['_randtree']['cohort']
assert score['K']-1==cfg['_randtree']['effective_latent_dim']
print('NONNEURAL TREE CONTROL OK',flush=True)

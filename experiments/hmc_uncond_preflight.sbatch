#!/bin/bash
set -euo pipefail
ROOT=/scratch/midway3/dpurizhansky/microbiome
cd "$ROOT"
CFG=${CFG:-configs/treevae/hmc_uncond/hmc/s0__hmc_qc_ltn_nonneural_learned.json}
export CFG
bash experiments/holdout_preflight.sbatch
bash experiments/py.sh - <<'PY'
import json,os
from pathlib import Path
name=Path(os.environ['CFG']).stem
run=Path('outputs/_smoke_holdout')/name
split=json.loads((run/'holdout_split.json').read_text())
cov=json.loads((run/'metrics_cov_test.json').read_text())
assert split['n_rows']==109443,split['n_rows']
assert len(split['n_test_per_batch'])==322,len(split['n_test_per_batch'])
assert cov['K']==130,cov['K']
print('HMC COHORT VERIFIED: 109443 samples, 322 studies, 130 genera; observed count depth.',flush=True)
PY

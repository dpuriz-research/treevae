#!/bin/bash
#SBATCH --job-name=ltngibbs
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ltn_gibbs_%x_%A_%a.log
# Polya-Gamma Gibbs LTN on single studies (experiments/run_ltn_gibbs_single.py).
#   MODE=validate            the sampler checks (experiments/validate_ltn_gibbs.py)
#   MODE=fit   array index -> (study, chain) over STUDIES x {0, 1}
#   MODE=score array index -> study
#   MODE=fitlong / scorelong: the same with the logn start, 30,000 iterations
#   MODE=dtm   array index -> study: the single-population DTM (run_dtm_bayes_single.py)
#   MODE=dm    the same for the flat DM
#   MODE=lamsweep index -> (lambda arm in 1 10 100 hp diag) x study: one 10,000-iteration chain, then scored
set -euo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
STUDIES=(HMP_2012 QinJ_2012 MehtaRS_2018 SchirmerM_2016 ZeeviD_2015 LifeLinesDeep_2016)
i=${SLURM_ARRAY_TASK_ID:-0}
case "$MODE" in
  validate) exec $PY experiments/validate_ltn_gibbs.py ;;
  fit)      exec $PY experiments/run_ltn_gibbs_single.py fit --study "${STUDIES[$((i / 2))]}" --chain $((i % 2)) ;;
  score)    exec $PY experiments/run_ltn_gibbs_single.py score --study "${STUDIES[$i]}" ;;
  fitlong)  exec $PY experiments/run_ltn_gibbs_single.py fit --study "${STUDIES[$((i / 2))]}" --chain $((i % 2)) \
                 --init logn --iters 30000 --burn 10000 --thin 20 --out-root outputs/ltn_gibbs_single_long ;;
  scorelong) exec $PY experiments/run_ltn_gibbs_single.py score --study "${STUDIES[$i]}" \
                 --out-root outputs/ltn_gibbs_single_long --recon-steps 300 ;;
  dtm)      exec $PY experiments/run_dtm_bayes_single.py --study "${STUDIES[$i]}" ;;
  dm)       exec $PY experiments/run_dtm_bayes_single.py --model dm --study "${STUDIES[$i]}" ;;
  lamsweep) ARMS=(1 10 100 hp diag); A=${ARMS[$((i / 6))]}; ST=${STUDIES[$((i % 6))]}; OUT=outputs/ltn_gibbs_lam/$A
            if [ "$A" = diag ]; then X="--cov diag"; else X="--lam $A"; fi
            $PY experiments/run_ltn_gibbs_single.py fit --study "$ST" --chain 0 --init logn --iters 10000 --burn 4000 --thin 10 --out-root $OUT $X
            exec $PY experiments/run_ltn_gibbs_single.py score --study "$ST" --out-root $OUT --recon-steps 100 ;;
esac

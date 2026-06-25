#!/usr/bin/env bash
# Retrain the cMD species-level model zoo on the current cohort (K=130 after the
# family-guarded synonym fix).  HMC models are genus-level (K=61) and unaffected,
# so they are intentionally NOT retrained here.
#
#   default            tree,    fixed         (the STANDARD model)
#   models/cmd_tree    tree,    random_effect
#   models/cmd_flat    flat,    random_effect
#   models/cmd_dmtree  dm_tree, random_effect
#   models/cmd_dmflat  dm_flat, random_effect
#   models/cmd_re      tree,    random_effect (legacy duplicate of cmd_tree)
#   models/cmd_mbgan   MBGAN baseline (120 ep)
#   models/taxapln_*   tree / flat / MBGAN over the 9 TaxaPLN cohorts
#
# Runs sequentially (machine is CPU-only); a failure in one model is logged and
# the run continues with the next.  Per-model artifacts land in each out-dir;
# this script also tees a progress log.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python}"
DEF=configs/treevae/default.json
TAX=configs/treevae/taxapln.json
MODELS=outputs/treevae/models
PROG=outputs/treevae/_retrain_progress.log
: > "$PROG"

run() {           # run <label> <command...>
  local label="$1"; shift
  echo "=== [$(date '+%H:%M:%S')] START $label ===" | tee -a "$PROG"
  if "$@" >>"$PROG" 2>&1; then
    echo "=== [$(date '+%H:%M:%S')] OK    $label ===" | tee -a "$PROG"
  else
    echo "=== [$(date '+%H:%M:%S')] FAIL  $label (exit $?) ===" | tee -a "$PROG"
  fi
}

run default        $PY experiments/train_treevae.py --config $DEF
run cmd_tree       $PY experiments/train_treevae.py --config $DEF --model tree    --batch-mode random_effect --out-dir $MODELS/cmd_tree
run cmd_flat       $PY experiments/train_treevae.py --config $DEF --model flat    --batch-mode random_effect --out-dir $MODELS/cmd_flat
run cmd_dmtree     $PY experiments/train_treevae.py --config $DEF --model dm_tree --batch-mode random_effect --out-dir $MODELS/cmd_dmtree
run cmd_dmflat     $PY experiments/train_treevae.py --config $DEF --model dm_flat --batch-mode random_effect --out-dir $MODELS/cmd_dmflat
run cmd_re         $PY experiments/train_treevae.py --config $DEF --model tree    --batch-mode random_effect --out-dir $MODELS/cmd_re
run cmd_mbgan      $PY experiments/train_mbgan.py    --config $DEF --epochs 120 --out-dir $MODELS/cmd_mbgan
run taxapln_tree   $PY experiments/train_treevae.py --config $TAX --model tree --out-dir $MODELS/taxapln_tree
run taxapln_flat   $PY experiments/train_treevae.py --config $TAX --model flat --out-dir $MODELS/taxapln_flat
run taxapln_mbgan  $PY experiments/train_mbgan.py    --config $TAX --epochs 150 --out-dir $MODELS/taxapln_mbgan

echo "=== [$(date '+%H:%M:%S')] ALL DONE ===" | tee -a "$PROG"

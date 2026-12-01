#!/usr/bin/env bash
# Pre-flight for the cMD rebuild. Run on the cluster from the repo root:
#   bash experiments/preflight_cmd.sh
#
# Verifies the three things that can silently ruin the run:
#   1. the rerun config dirs are actually PRESENT (sbatch does not check CFGDIR
#      at submit time -- a missing dir fails per-task at runtime, which looks
#      exactly like a fast successful array)
#   2. the configs carry the NEW cohort definition, not the old one
#   3. src/ carries the code the new configs depend on
# Exits non-zero if anything fails, so it is safe to chain:  ... && sbatch ...
set -uo pipefail
cd "$(dirname "$0")/.." 2>/dev/null || true
FAIL=0
ok(){ printf '  \033[32mPASS\033[0m  %s\n' "$1"; }
no(){ printf '  \033[31mFAIL\033[0m  %s\n' "$1"; FAIL=1; }

echo "== 1. rerun config sets present with the right counts =="
for pair in "rerun_cmd_gold 61" "rerun_cmd_best 21" "rerun_cmd_zoo 168"; do
  set -- $pair; d="configs/treevae/$1"; want="$2"
  if [ ! -d "$d" ]; then no "$d MISSING -- you have not synced yet"; continue; fi
  got=$(ls "$d"/*.json 2>/dev/null | wc -l | tr -d ' ')
  [ "$got" = "$want" ] && ok "$d has $got configs" || no "$d has $got, expected $want"
done

echo
echo "== 2. configs carry the NEW cohort definition =="
C=configs/treevae/rerun_cmd_gold/disease_nonnewborn_dtm_iid_elbo.json
if [ ! -f "$C" ]; then
  no "$C missing (old configs would be named ..._dtm_elbo.json, without _iid)"
else
  grep -q '"min_study_participants": 50'            "$C" && ok "min_study_participants = 50" || no "min_study_participants NOT 50"
  grep -q '"one_per_subject": true'                 "$C" && ok "one_per_subject = true"      || no "one_per_subject missing"
  grep -q '"batch_presence_order": "before_prevalence"' "$C" && ok "batch_presence_order = before_prevalence" || no "batch_presence_order wrong"
  grep -q '"subject_col": "subject_id"'             "$C" && ok "subject_col set"             || no "subject_col missing"
  grep -q '"sample_mode": "iid"'                    "$C" && ok "sample_mode = iid"           || no "sample_mode not iid"
fi
n_hmc=$(grep -l '"loader": "hmc"' configs/treevae/rerun_cmd_*/*.json 2>/dev/null | wc -l | tr -d ' ')
[ "$n_hmc" = "0" ] && ok "0 HMC configs in the rerun sets" || no "$n_hmc HMC configs leaked into the rerun sets"

echo
echo "== 3. src/ carries the code the configs depend on =="
grep -q 'days_from_first_collection' src/dataset.py && ok "dataset.py has chronological dedup" || no "dataset.py is STALE (no chronological dedup)"
grep -q 'Study-size thresholds'      src/dataset.py && ok "dataset.py has reordered size filter" || no "dataset.py size filter NOT reordered"
grep -q 'min_study_samples'          src/treevae/data.py && ok "data.py exposes min_study_samples" || no "data.py stale"
grep -q 'def apply_dedup'            experiments/gen_configs.py && ok "gen_configs.py has apply_dedup" || no "gen_configs.py stale"

echo
echo "== 4. HMC results untouched =="
if [ -d outputs/gold/hmc_qc ]; then
  n=$(find outputs/gold/hmc_qc -name best_model.pt 2>/dev/null | wc -l | tr -d ' ')
  ok "outputs/gold/hmc_qc present ($n checkpoints)"
else
  echo "  ----  outputs/gold/hmc_qc not on this machine (fine if HMC only lives locally)"
fi

echo
if [ "$FAIL" = "0" ]; then
  echo "ALL CHECKS PASSED -- safe to submit:"
  echo "  sbatch --array=0-60%24  --export=ALL,CFGDIR=configs/treevae/rerun_cmd_gold experiments/gold.sbatch"
  echo "  sbatch --array=0-20%24  --export=ALL,CFGDIR=configs/treevae/rerun_cmd_best experiments/gold.sbatch"
  echo "  sbatch --array=0-119%24 --export=ALL,CFGDIR=configs/treevae/rerun_cmd_zoo  experiments/gold.sbatch"
else
  echo "SOMETHING FAILED -- do NOT submit. Most likely fix, from the LOCAL repo root:"
  echo "  ./sync_to_dsi.sh"
fi
exit "$FAIL"

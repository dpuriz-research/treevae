#!/usr/bin/env bash
#SBATCH --job-name=holdpre
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# 90 min: a 2-epoch fit plus four bundle loads (one per scorer); an HMC bundle
# is ~3-5 min.
#SBATCH --time=01:30:00
#SBATCH --output=holdout_preflight_%j.log
#
# One held-out config end to end before the 4,250-task arrays go out: train 2
# epochs, then score with all three scorers in test-only mode, into
# outputs/_smoke_holdout/<name> (never outputs/holdout/, so a preflight result
# cannot be mistaken for a replicate). Submitted per loader by
#   ./experiments/holdout_submit.sh preflight
# CFG (env) is the config to run.
set -euo pipefail

for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/holdout_aggregate.py" ]; then
    ROOT="${cand}"; break
  fi
done
[ -n "${ROOT:-}" ] || { echo "FATAL: submit from the repo root" >&2; exit 1; }
cd "${ROOT}"
export PYTHONUNBUFFERED=1
: "${CFG:?set CFG to a configs/treevae/holdout/<loader>/*.json path}"

NAME="$(basename "${CFG}" .json)"
OUT="outputs/_smoke_holdout/${NAME}"
run() { REQUIRE='torch, pandas, sklearn' bash experiments/py.sh "$@"; }
echo "preflight ${NAME}  host $(hostname)  $(date "+%Y-%m-%dT%H:%M:%S")"
run experiments/train_treevae.py --config "${CFG}" --epochs 2 --out-dir "${OUT}"
SCORE=(--run-dir "${OUT}" --require-holdout --min-batch-n 15)
run experiments/evaluate_paper_metrics.py "${SCORE[@]}" --out-csv "${OUT}/_paper.csv"
run experiments/evaluate_cov_frobenius.py "${SCORE[@]}" --out-dir "${OUT}"
run experiments/evaluate_mmd.py "${SCORE[@]}" --out-dir "${OUT}"
run - "${OUT}" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
split = json.loads((out / "holdout_split.json").read_text())
print(f"split: {split['n_train']} train / {split['n_test']} test, "
      f"min test rows per batch {min(split['n_test_per_batch'])}")
for stem in ("metrics_paper_test", "metrics_cov_test", "metrics_mmd_test"):
    d = json.loads((out / f"{stem}.json").read_text())
    assert d["eval_split"] == "test" and d["n_eval_rows"] == split["n_test"], stem
    print(f"{stem}: n_eval_rows={d['n_eval_rows']} n_batches_scored={d['n_batches_scored']}")
print("PREFLIGHT OK")
EOF

#!/usr/bin/env bash
#SBATCH --job-name=100kpdcmd
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-63%16
#SBATCH --output=sec331_100k_rootdepth_pln_cmd_%A_%a.log
#
# ROOT-COUNT ABLATION FOR THE PLN FAMILY. cMD cohorts, 64 configs.
#
# The 180-cell root-count sweep (configs/treevae/sec331_100k_rootdepth) covers
# DM/DTM/LN/LTN only. This is its PLN/PLN-Tree half, which thesis.tex's
# root-count paragraph describes but which had never been generated.
#
# ALL NINE ARMS RUN, for both families. The two Poisson arms are expressed as
# GENERATION-TIME depth laws (pln.py PLN_DEPTH_LAWS) rather than as a fitted
# second head: the arms ask what law N is DRAWN from, and answering it that way
# leaves the objective untouched, so no N is scored twice. Verified: elbo is
# bit-identical to all digits under all three laws, for both families.
#
#   poisrate -> depth_gen="poisson"
#       N ~ Poisson(lambda_b), lambda_b the batch's mean real depth, no z --
#       the same per-batch law the other four families run. Measured on
#       combined4 batch 0: generated N mean 24,095 against a real 24,094, at
#       Poisson dispersion (cv 0.006 = 1/sqrt(N)).
#
#   The COHORT-WIDE arm (the prose's scalar log-normal Poisson head) gets no
#   cell for either family, for two different reasons:
#     PLN-Tree -- its first layer already IS that head: Z^1 ~ N(mu_1(z),
#         sigma_1^2), X^1|Z^1 ~ Poisson(exp(Z^1)) == the total N, which is the
#         prose's phi_0 equation. So its Nreal cell IS the cohort-wide cell.
#         Label it in the table; do not train a duplicate.
#     PLN -- it has no scalar head at all. Its total is Poisson(sum_k
#         exp(phi_nk)), a sum of K rates that also produce the composition. A
#         scalar head on top would model N twice; one REPLACING it leaves
#         softmax(phi) with a separate total, which is LN + a Poisson head --
#         the ln_pois family already in the sweep. N/A by construction.
#
# A FITTED second head (poisson_depth=True) stays refused for both, and should:
# it would put two terms on the same observed N.
#
# NOTE what the fixed rungs will show, because it is a RESULT and not a bug:
# these families have no conditioning mode, so at a fixed depth they still
# GENERATE N. Measured on combined4 PLN at count_depth=1000: the data's row
# sums are exactly 1000 (sd 0.00) while the model generates mean 1482, sd 202.
# That mismatch also inflates generated richness, since richness rises with
# depth -- so gen_richness_rmse on these rungs reads the depth mismatch, not
# only the composition. It is the direct answer to the ablation's question for
# these two families: at a fixed root count they cannot condition, and it
# costs them. Report it that way.
#
# Covariance: RANK-8 low-rank+diagonal for both members, uz_type=mhattn.
# Three reasons that agree: it is what thesis.tex's root-count paragraph
# already states for these two families; it is what the rarefaction sweep
# pins, so the two depth axes differ only in HOW N is set; and PLN-Tree has
# no glasso form at all (chain_cov is a per-level transition kernel, not one
# global precision matrix -- cell() raises rather than emitting it), so
# lowrank is the only shape PLN and PLN-Tree can BOTH carry. LTN/LN keep
# GL(lambda=1) in the 180-cell half, as before.
#
# Own run root (outputs/sec331_100k_rootdepth_pln), so the 180 existing
# root-count runs and the 40 rarefaction runs are untouched.
#
# Submit FROM THE REPO ROOT:
#   cd ~/microbiome && sbatch experiments/sec331_100k_rootdepth_pln_cmd.sbatch
#
# Thin wrapper: sets CFGDIR and hands off to gold.sbatch, which carries repo
# discovery, the per-node python search, and the model -> entrypoint routing.
set -euo pipefail
for cand in "${REPO:-}" "${SLURM_SUBMIT_DIR:-}" "$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)"; do
  if [ -n "${cand}" ] && [ -f "${cand}/experiments/gold.sbatch" ]; then ROOT="${cand}"; break; fi
done
if [ -z "${ROOT:-}" ]; then
  echo "FATAL: could not locate the repo root. Submit from it:" >&2
  echo "  cd ~/microbiome && sbatch experiments/sec331_100k_rootdepth_pln_cmd.sbatch" >&2
  exit 1
fi
export PYTHONUNBUFFERED=1
export CFGDIR="${CFGDIR:-configs/treevae/sec331_100k_rootdepth_pln/cmd}"
N_CFG=$(find "${ROOT}/${CFGDIR}" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
if [ -n "${SLURM_ARRAY_TASK_COUNT:-}" ] \
   && [ "${SLURM_ARRAY_TASK_ID:-0}" = "${SLURM_ARRAY_TASK_MIN:-0}" ] \
   && [ "${N_CFG}" -gt "${SLURM_ARRAY_TASK_COUNT}" ]; then
  echo "NOTE: ${N_CFG} configs in ${CFGDIR}, this array covers ${SLURM_ARRAY_TASK_COUNT}"
fi
exec bash "${ROOT}/experiments/gold.sbatch"

#!/bin/bash
#SBATCH --job-name=betaeval
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/reevaluate_selected_beta_%j.log
# Evaluation only (no training): latent figures and the Gibbs table at the
# reconstruction-limited beta selection (1000->10), from existing checkpoints.
set -euxo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
$PY experiments/select_latent_figure_beta.py
$PY experiments/build_thesis_latent_figures.py
$PY experiments/insert_thesis_latent_figures.py
$PY experiments/plot_latent_posterior_vs_prior.py --seed 0 \
  --models "DTM::outputs/full_healthy_factorial/s0/healthy_dtm_studyon_neural;LTN::outputs/full_healthy_factorial/s0/healthy_ltn_studyon_neural" \
  --out-dir outputs/thesis_supplements/figures --stem latent_uz_posterior_vs_prior_recolour
cp outputs/thesis_supplements/figures/latent_uz_posterior_vs_prior_recolour_s0.pdf overleaf_upload/thesis/thesis_assets/latent_uz_posterior_vs_prior.pdf
$PY experiments/compare_pooled_vae_gibbs.py --render
echo ALL_DONE

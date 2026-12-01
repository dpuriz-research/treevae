#!/bin/bash
#SBATCH --job-name=betaupdate
#SBATCH --account=pi-marlee
#SBATCH --partition=caslake
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/beta_selection_update_%j.log
# Everything downstream of the reconstruction-limited beta selection (1000->10,
# hold 1000, 400/decade), plus recoloured latent figures. Sequential.
set -euxo pipefail
cd /scratch/midway3/dpurizhansky/microbiome
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PY=/home/dpurizhansky/.conda/envs/genai/bin/python
SEL=outputs/thesis_completion_20261110/selected_single_study_runs.tsv
# 1. single-study LTN at the selected schedule (the six the single-study table uses)
awk -F'\t' 'NR>1 && ($1=="LifeLinesDeep_2016" || $1=="AsnicarF_2021") && $2<=2 {print $4}' $SEL | while read cfg; do
  out=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['out_dir'])" "$cfg")
  [ -f "$out/best_model.pt" ] || $PY experiments/train_treevae.py --config "$cfg"
done
# 2-3. decoder-free LTN at the same schedule, then the single-study table
$PY experiments/single_study_decoder_table.py prepare
for t in 0 1 2 3 4 5; do $PY experiments/single_study_decoder_table.py train --task $t; done
$PY experiments/single_study_decoder_table.py publish
# 4. pooled LTN row of the three-study Gibbs table
$PY experiments/compare_pooled_vae_gibbs.py --render
# 5. figure selection, all seven latent figures (recoloured), captions
$PY experiments/select_latent_figure_beta.py
$PY experiments/build_thesis_latent_figures.py
$PY experiments/insert_thesis_latent_figures.py
# 6. main latent figure (factorial study-conditioned DTM / LTN, seed 0), recoloured
$PY experiments/plot_latent_posterior_vs_prior.py --seed 0 \
  --models "DTM::outputs/full_healthy_factorial/s0/healthy_dtm_studyon_neural;LTN::outputs/full_healthy_factorial/s0/healthy_ltn_studyon_neural" \
  --out-dir outputs/thesis_supplements/figures --stem latent_uz_posterior_vs_prior_recolour
cp outputs/thesis_supplements/figures/latent_uz_posterior_vs_prior_recolour_s0.pdf overleaf_upload/thesis/thesis_assets/latent_uz_posterior_vs_prior.pdf
echo ALL_DONE

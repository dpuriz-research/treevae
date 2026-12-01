# Batch-conditioned microbiome generators

Generative models for sparse microbiome compositions, compared on identical
cohorts, trees, splits, and scoring. The modeled covariate is the study or
sequencing batch. Phenotypes remain metadata for evaluation.

The active implementation is intentionally limited to four model families:

| family | config model | implementation | abundance model |
|---|---|---|---|
| TreeRatioVAE / LTN | `tree`, `ltn_cov` | `TreeRatioVAE`, `LTNCovVAE` | tree-binomial cascade with optional stochastic node residual |
| LN | `flat`, `ln_cov` | `FlatVAE`, `LNCovVAE` | tree-free logistic-normal / multinomial |
| DTM | `dm_tree` | `TreeDMVAE` | per-node Beta-Binomial / Dirichlet-tree multinomial |
| MB-GAN | `mbgan` | `MBGAN` | conditional WGAN-GP |

All VAE models share the same encoder and batch-conditioning scaffold. The
encoder produces a batch-corrected latent `u`; the batch enters through the
MrVI-style `u → z` residual; the decoder is covariate-free. This keeps changes
in fidelity attributable to the abundance family rather than a different
conditioning path.

The tree-free DM control and the other exploratory families are no longer
active. Their source, configs, tests, and pre-prune snapshots are recoverable in
`archive/legacy_20260823_model_prune/` (gitignored). Historical notebooks,
slides, result tables, and trained outputs remain in place as research evidence.

## Layout

```text
src/treevae/
  model.py          shared VAE scaffold; TreeRatioVAE (LTN) and FlatVAE (LN)
  dm.py             TreeDMVAE (DTM)
  ltn_cov.py        explicit-covariance LTN/LN variants
  mbgan.py          MB-GAN
  loader.py         dataset and active-model dispatch
  tree.py           tree-ratio likelihood, transforms, and count sampling
  data.py / hmc.py  curatedMetagenomicData and HMC loaders
src/components.py   neural blocks, u→z conditioners, gate objectives
experiments/
  train_treevae.py  LTN/LN/DTM trainer
  train_mbgan.py    MB-GAN trainer
  gen_configs.py    active config-catalog inventory and validator
  score_one.py      h²/MMD² scoring for one run
configs/treevae/    active JSON experiment catalog
dashboard/          exploration, comparison, and job-launch UI
docs/               slides, result summaries, and model-family review
tests/              active model smoke and numerical likelihood checks
```

## Quick start

```bash
pip install -r requirements.txt

# Confirm every surviving JSON belongs to an active family.
python experiments/gen_configs.py --validate

# Train and score an existing catalog entry.
python experiments/train_treevae.py \
  --config configs/treevae/gold/combined4_ltn_iid_elbo.json
python experiments/score_one.py \
  --config configs/treevae/gold/combined4_ltn_iid_elbo.json

# Numerical and end-to-end checks.
python tests/test_models_smoke.py
python tests/test_likelihoods.py
python tests/test_uz_modules.py
```

Launch the dashboard with `./dashboard/run_dashboard.sh`. See
[`CLAUDE.md`](CLAUDE.md) for the detailed design history and
[`docs/model_family_review_20260823.md`](docs/model_family_review_20260823.md)
for the LTN-vs-DM diagnosis and model recommendation.

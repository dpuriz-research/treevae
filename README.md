# Generative models of heterogeneity in pooled microbiome data

Code, run configurations and paper source for

> D. Purizhansky. *Generative Models of Heterogeneity in Compositional Microbiome
> Data and the Batch-Corrected Latent Space.* Master's thesis, Department of
> Statistics, University of Chicago, 2026 (advisor: Li Ma).

The model adapts the hierarchical latent structure of multi-resolution
variational inference (MrVI) to compositional count data. A shared latent
representation `u` is mapped to a study-specific representation
`z = u + g(u, s)` by a learned study residual, and `z` parameterizes one of six
count likelihoods: Dirichlet-multinomial (DM), Dirichlet-tree multinomial (DTM),
logistic-normal (LN), logistic-tree normal (LTN), Poisson log-normal (PLN) and
PLN-Tree. Every model is scored on held-out samples from each study.

## Repository layout

| Path | Contents |
|---|---|
| `src/treevae/` | Models, study maps (`u → z`), latent priors, held-out split, data loaders |
| `experiments/` | Training, config generators, scorers, aggregation, table and figure renderers, SLURM launchers |
| `configs/treevae/holdout/` | The 4,250 held-out replicates (five seeds) behind the main results tables |
| `configs/treevae/sec331*/` | The source configs the held-out replicates were generated from |
| `configs/treevae/{u_only_beta_20261111,beta*,full_healthy_factorial}/` | KL-weight schedule sweeps |
| `configs/treevae/{hsingle*,section4_beta100to10,covariance_nodec}/` | Single-study, decoder-free and MCMC-comparison runs |
| `experiments/*_runs.tsv` | Run manifests: which config produced which reported score |
| `tests/` | Unit tests for the likelihoods, study maps, held-out split and scorers |
| `paper/` | LaTeX source of the arXiv version (`thesis.tex`, `thesis.bbl`, `references.bib`, `thesis_assets/`) |
| `assets/` | Phylogenetic trees: MetaPhlAn3 species tree (cMD) and a de novo Greengenes2 16S tree (HMC) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data (not included)

Place the two public datasets at the repository root:

- **curatedMetagenomicData** ([Pasolli et al., 2017](https://bioconductor.org/packages/curatedMetagenomicData/)):
  stool relative abundances and metadata exported to
  `curatedMetagenomicData_output/relative_abundance.parquet`,
  `sample_metadata.parquet` and `taxonomy.parquet`.
- **Human Microbiome Compendium** ([Abdill et al., 2025](https://doi.org/10.1016/j.cell.2024.12.017)):
  `hmc_data/taxonomic_table.csv.gz`, `hmc_data/sample_metadata.tsv` and
  `hmc_data/projects.csv`.

## Reproducing the paper

1. **Train one model:**
   `python experiments/train_treevae.py --config configs/treevae/holdout/cmd/<config>.json`.
   On a SLURM cluster, `experiments/holdout_submit.sh preflight|train|score` runs the
   whole held-out sweep through `experiments/gold.sbatch`. Pass your own account and
   partition to `sbatch`.
2. **Score and aggregate:** `holdout_submit.sh score` runs
   `evaluate_paper_metrics.py` (Bray–Curtis energy, richness) and
   `evaluate_cov_frobenius.py` (off-diagonal covariance) on test rows only. Then
   `python experiments/holdout_aggregate.py` averages the five seeds.
3. **Render the results tables:** `python experiments/render_current_ch3_tables.py --holdout`.
4. **Additional analyses:**
   - KL-weight schedules: `u_only_beta.py`;
   - decoder-free models: `section4_beta100to10.py`, `single_study_decoder_table.py`,
     `pooled_decoder_table.py`;
   - comparison with single-study MCMC samplers: `compare_pooled_vae_gibbs.py`,
     `render_gibbs_runtime.py`;
   - latent-space figures: `refresh_u_only_latent_figures.py`,
     `plot_latent_posterior_vs_prior.py`;
   - dataset and cohort tables: `dataset_comparison_table.py`, `cohort_table.py`.

Scripts in `experiments/` use repository-relative paths and expect to be run from
the repository root.

## Tests

```bash
python tests/test_models_smoke.py
python tests/test_likelihoods.py
python tests/test_holdout.py
```

## Notes

- Figures 1–3 (dataset summaries) and Figure 4 (graphical model) are included in
  `paper/thesis_assets/` as rendered files; the code that drew them is not part of
  this repository.
- The full research history, including exploratory sweeps, notebooks and the
  dashboard, is on the `research-archive` branch.

## License

MIT; see `LICENSE`.

# HMC-QC latent model zoo (2026-08-24)

This immutable catalog contains 188 HMC-QC-only training tasks
(`0-187`). It does not contain the historical `hmc_denovo` cohort.

The multinomial total/depth arm compares N=500, 5,000, 20,000, and 100,000
while holding the cohort/tree definition fixed. The core seed is 42; focused
LTN/DTM replications additionally use seeds 7 and 2026.

The filename `assets/hmc_denovo_tree.nwk` describes how the broad Greengenes2
tree asset was inferred. At runtime the HMC loader selects taxa on the exact
post-QC cohort, excludes the fully unclassified all-NA column, requires every
selected taxon to be covered by the asset, and prunes the tree to exactly those
taxa. The 20,000-row cap applies only after that full-cohort tree definition.

Local preflight:

```bash
bash experiments/preflight_hmc_qc_zoo.sh
```

After the user runs `./sync_to_dsi.sh`, submit from `~/microbiome`:

```bash
bash experiments/preflight_hmc_qc_zoo.sh
sbatch experiments/hmc_qc_zoo_20260824.sbatch
```

After all 188 checkpoints finish, run the prior-only, zoo-filtered
evaluation array:

```bash
sbatch experiments/hmc_qc_zoo_20260824_eval.sbatch
```

Do not add, remove, or edit JSON files in this directory while the array is in
flight; each task resolves its config from the sorted immutable catalog.

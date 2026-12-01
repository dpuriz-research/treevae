# Held-out tail calibration: new paired analysis

This reanalysis uses the five saved test splits and the thesis-selected covariance arm for each LTN and PLN–Tree cohort. Every delta is transformed minus baseline for the same trained arm and seed. Negative MMD/BC/F deltas mean closer fit; negative richness deltas mean lower error. These are post-hoc comparisons on the same held-out tests, so setting rankings are exploratory.

## Key result: HMC separates LTN from PLN–Tree

- At T=0.3, c=0.001, HMC LTN richness RMSE falls by 13.71 taxa, but prior CLR MMD² changes by +0.00178 ± 0.00046 (paired 95% t half-width across five seeds). Only 105/322 studies improve their five-seed mean MMD².
- The same calibration of HMC PLN–Tree reduces richness RMSE by 14.14 taxa and changes prior MMD² by -0.00661 ± 0.00069; 275/322 studies improve.
- At T=0.5, c=0.001, HMC LTN still has MMD² delta +0.00039, whereas PLN–Tree has -0.00780 and richness RMSE 10.75.

The HMC MMD direction persists across study-size quartiles:

| Held-out study-size quartile | LTN mean ΔMMD² | PLN–Tree mean ΔMMD² |
|---|---:|---:|
| 1 (n=15–25) | +0.00159 | -0.00540 |
| 2 (n=25–50) | +0.00102 | -0.00736 |
| 3 (n=50–93) | +0.00187 | -0.00785 |
| 4 (n=95–500) | +0.00266 | -0.00585 |

## Cutoff sensitivity

Among the 10 selected cohort/model cells, c=0.001 worsens mean prior CLR MMD² in 1/10 at T=0.3 and 1/10 at T=0.5. The larger cutoff c=0.01 worsens it in 9/10 and 6/10, respectively. The larger cutoff is a poor default in this saved grid.

## T=0.3, c=0.001: all selected cells

| Cohort | Family | Covariance | Δ richness RMSE | Δ prior BC | Δ CLR MMD² | MMD-improved studies |
|---|---|---|---:|---:|---:|---:|
| cMD-4 | LTN | glasso100 | -47.04 | -0.00115 | -0.00929 | 4/4 |
| cMD-4 | PLN–Tree | full | -33.00 | -0.00014 | -0.00410 | 4/4 |
| cMD-10 | LTN | glasso10 | -25.33 | +0.00084 | -0.00297 | 8/10 |
| cMD-10 | PLN–Tree | full | -18.39 | +0.00037 | -0.00248 | 9/10 |
| Disease | LTN | glasso1 | -24.26 | +0.00008 | -0.00251 | 33/45 |
| Disease | PLN–Tree | lowrank | -23.62 | -0.00012 | -0.00212 | 31/45 |
| Healthy | LTN | glasso1 | -26.39 | +0.00023 | -0.00169 | 28/36 |
| Healthy | PLN–Tree | lowrank | -20.20 | +0.00097 | -0.00102 | 23/36 |
| HMC | LTN | diag | -13.71 | +0.00013 | +0.00178 | 105/322 |
| HMC | PLN–Tree | full | -14.14 | -0.00005 | -0.00661 | 275/322 |

## Reproducibility and interpretation

- Source: `outputs/holdout/s{0..4}/sec331_100k/<cohort>/<run>/metrics_{paper,mmd,cov}_test*.json` and paired `metrics_{mmd,cov}_per_batch_test*.csv`.
- `calibration_summary.csv` contains all 40 selected cell × setting comparisons, baseline and transformed means, and paired seed intervals. `calibration_study_deltas.csv` contains per-study five-seed mean MMD and F changes. `calibration_seed_deltas.csv` retains the five paired seed differences. `calibration_hmc_quartiles.csv` gives the study-size breakdown above.
- The current thesis selects covariance arms using five-seed prior BC on the same test splits. The temperature settings were scored on those splits as well. These results characterize saved experiments; they do not provide an untouched final test set for choosing a setting.
- MMD² is an unbiased estimator and can be slightly negative for finite samples. The comparison uses the same cohort kernel bandwidth and test split within each paired seed.
- No biological phenotype validation is used here.

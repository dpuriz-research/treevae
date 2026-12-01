# New analyses of the held-out Chapter 3 experiments

These analyses use the five current held-out runs selected by `\holdouttrue` in `thesis.tex`. They produce new comparisons from saved test scores and per-study diagnostics. No models were retrained and no samples were regenerated.

## Results worth considering for the thesis

### 1. Tail calibration changes more than richness

At the selected covariance arms, (T=0.3,c=0.001) lowers prior richness RMSE in all 10 LTN/PLN–Tree cohort cells. The distributional effect depends on the model and cohort. On HMC, LTN's richness RMSE falls by **13.71 taxa**, while prior CLR MMD² rises by **0.00178 ± 0.00046** across paired seeds; only **105/322** studies improve their five-seed mean MMD². HMC PLN–Tree's richness RMSE falls by **14.14 taxa** and MMD² falls by **0.00661 ± 0.00069**; **275/322** studies improve. The direction for each model persists across all four HMC study-size quartiles.

The cutoff is consequential: (c=0.01) worsens mean prior MMD² in **9/10** selected cells at (T=0.3) and **6/10** at (T=0.5). At (c=0.001), only **1/10** worsens at either temperature. [Detailed results](calibration_findings.md) · [figure](calibration_effects.pdf) · [all contrasts](calibration_summary.csv)

### 2. Some covariance choices are sensitive to seed selection

Leave-one-seed-out selection keeps the same covariance choice in all five folds for **13/20** cohort × Gaussian-family cells. cMD-10 PLN–Tree changes among full, low-rank, and diagonal arms; its out-of-seed selected prior Bray–Curtis mean is **0.01989**, versus **0.01731** for fixed DTM. The paired difference is **+0.00259 ± 0.00738**, so this does not establish a DTM advantage. cMD-4 and Healthy consistently select PLN–Tree, while HMC consistently selects DTM among all 23 main arms.

Within LTN, covariance selection improves out-of-seed prior Bray–Curtis relative to fixed diagonal on cMD-10, Disease, and Healthy. This supports a tuned LTN baseline, while its prior generative fit remains a separate question from its latent-space design. [Detailed results](selection_findings.md) · [covariance summary](selection_covariance.csv) · [all-arm summary](selection_all_arms.csv)

### 3. The covariance sampling reference changes the study-size story

In Disease, Spearman correlation between held-out study size and raw prior off-diagonal covariance distance (F) is **−0.72 to −0.76** across DTM, LTN, and PLN–Tree. For (F-F_{\mathrm{ref}}), it is **−0.32 to −0.02**. In HMC, raw (F) correlations are **−0.39 to −0.17** and reference-adjusted correlations are **−0.18 to +0.22**. Much of the raw trend therefore tracks finite-sample covariance variation. (F_{\mathrm{ref}}) is a reference scale, not a lower bound.

Prior CLR MMD² also declines with study size for DTM and PLN–Tree, but study size is observational and the MMD test sample is capped at 500. This association does not show that increasing a study's size would cause better fit. [Detailed results](study_size_findings.md) · [figure](study_size_diagnostic.pdf) · [correlations](study_size_correlations.csv)

## Reproduce

From the repository root:

```bash
MPLCONFIGDIR=/private/tmp/mpl-calibration python3 experiments/holdout_calibration_analysis.py
python3 experiments/holdout_selection_robustness.py
MPLCONFIGDIR=/private/tmp/mpl-study-size python3 experiments/holdout_study_size_diagnostic.py
```

Inputs are under `outputs/holdout/s0` through `s4`. The calibration analysis uses paired baseline and transformed scores plus per-study CSVs; the selection analysis uses all 575 main-matrix seed × arm score files; the study-size analysis uses per-study MMD and covariance files for Disease and HMC. Scripts validate the expected seeds and study sets.

The existing model and temperature arms were scored on the same held-out splits used to compare them. These analyses characterize robustness and metric behavior within those saved experiments. They do not provide an untouched final test set or evaluate unseen studies. No phenotype validation is used.

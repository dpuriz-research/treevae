# Study-size diagnostic on held-out prior generation

This analysis uses five held-out seeds for the selected DTM, LTN, and PLN-Tree arms in Disease (45 studies) and HMC (322 studies). Each study contributes one five-seed mean; study-size quartiles have approximately equal numbers of studies.

## Main findings

- **Disease:** Spearman ρ between test-study size and raw prior F: DTM -0.75, LTN -0.72, PLN-Tree -0.76; F_ref -0.79. After subtracting F_ref, ρ is DTM -0.32, LTN -0.02, PLN-Tree -0.26. This attenuation is consistent with a finite-sample contribution to raw F's size trend.
- **Disease MMD²:** Spearman ρ with full test-study size: DTM -0.67, LTN -0.38, PLN-Tree -0.63. These are descriptive across-study associations; the MMD calculation caps real samples at 500 per study.
- **HMC:** Spearman ρ between test-study size and raw prior F: DTM -0.39, LTN -0.17, PLN-Tree -0.34; F_ref -0.44. After subtracting F_ref, ρ is DTM -0.18, LTN +0.22, PLN-Tree -0.07. This attenuation is consistent with a finite-sample contribution to raw F's size trend.
- **HMC MMD²:** Spearman ρ with full test-study size: DTM -0.83, LTN -0.09, PLN-Tree -0.59. These are descriptive across-study associations; the MMD calculation caps real samples at 500 per study.
- **Disease model comparison:** LTN has lower prior MMD² than DTM in 0/45 studies across the four size quartiles.
- **Disease model comparison:** PLN-Tree has lower prior MMD² than DTM in 2/45 studies across the four size quartiles.
- **HMC model comparison:** LTN has lower prior MMD² than DTM in 0/322 studies across the four size quartiles.
- **HMC model comparison:** PLN-Tree has lower prior MMD² than DTM in 0/322 studies across the four size quartiles.

## Interpretation limits

- F_ref estimates the covariance distance expected from two finite samples of the same distribution. It is a reference scale, not a hard lower bound; F−F_ref may be negative.
- Study size is observational and may track protocols or population composition. The Spearman associations do not identify a causal effect of sample size.
- MMD² is an unbiased estimator and can be slightly negative. Its test side is capped at 500 samples, while prior F uses the full test study. The plotted x-axis is the full test-study size for both metrics.
- Disease uses shotgun species and HMC uses 16S genera, so compare models within a cohort. The selected covariance arms were chosen on held-out prior Bray–Curtis and these rankings are exploratory.

## Files

`study_size_seed.csv` contains seed/study values; `study_size_per_study.csv` contains five-seed means; `study_size_correlations.csv`, `study_size_quartiles.csv`, and `study_size_pairwise.csv` contain summaries. The figure is available as PDF and PNG.

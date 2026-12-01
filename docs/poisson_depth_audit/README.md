# Per-study Poisson depth audit

The active held-out `Npoisrate` cMD configs in `sec331_100k_rootdepth` set
`count_depth="n_reads"`, `rarefy_frac=0.001`, `min_rarefied_depth=1`, and
`depth_gen="poisson"`. For input read count `R_n`, the modeled row total is
`N_n = max(1, floor(0.001 × float32(R_n)))`. The `float32` cast precedes the
scaling in the implemented loader.

Each generated `N_n` is a Poisson draw. The single quantity associated with
study `s` is its rate `lambda_s`. For the LN, LTN, DM, and DTM heads, the
Poisson loss targets the **inner training split's** mean `N_n`; finite
optimization can yield a different fitted rate. PLN and PLN-Tree do not fit
that head. Their generator uses the **outer training split's** empirical mean
as `lambda_s` directly.

[`cmd_poisson_depth_reference.csv`](cmd_poisson_depth_reference.csv) contains
all four cMD cohorts, five held-out seeds, and every study in each cohort.
`reference_lambda_outer` is the reference for PLN/PLN-Tree; the
`reference_lambda_inner` column approximates the target of the fitted heads.
The script [`cmd_reference.py`](cmd_reference.py) reproduces metadata-only
filters, the deterministic per-study holdout split, and the global inner
validation split. It also compares study counts against historical full-cohort
metrics and active held-out metrics.

## Seed 0 examples

| Cohort | Study | Reference outer rate | Missing abundance-filtered rows |
| --- | --- | ---: | ---: |
| combined4 | HMP_2019_ibdmdb | 24,051 | 0 |
| combined4 | JieZ_2017 | 54,257 | 0 |
| combined4 | VatanenT_2016 | 21,094 | 3 |
| combined4 | YachidaS_2019 | 44,506 | 0 |
| combined10 | AsnicarF_2021 | 59,095 | 0 |
| combined10 | JieZ_2017 | 54,257 | 0 |
| combined10 | LifeLinesDeep_2016 | 36,577 | 0 |
| combined10 | MetaCardis_2020_a | 21,224 | 0 |
| combined10 | QinJ_2012 | 40,477 | 0 |
| combined10 | SchirmerM_2016 | 29,801 | 0 |
| combined10 | ShaoY_2019 | 20,086 | 53 |
| combined10 | VilaAV_2018 | 21,299 | 0 |
| combined10 | YachidaS_2019 | 44,584 | 0 |
| combined10 | ZeeviD_2015 | 33,695 | 0 |

The missing rows are the difference between metadata-only candidate counts
and the historical full-cohort `n_real_total` for the same study. Most likely
they fail richness or selected-taxon signal filters, which need the unavailable
relative-abundance table. The seed-0 candidate totals versus actual totals are:
combined4 **1,343 versus 1,340**, combined10 **7,903 versus 7,850**,
healthy nonnewborn **7,466 versus 7,433**, and disease nonnewborn **10,092
versus 10,060** after removing two entirely absent study levels. The active
test counts show the same shortfall. For all 405 rows of the CSV with zero
study-level exclusions, reconstructed and actual held-out study counts agree
across all five seeds. This supports the `cohort_matched_reconstruction` status
for their outer rates: if the historical and active runs used the same cohort
and the actual row set is a subset of the metadata-only candidates, the outer
rate is exactly recoverable from `number_reads` for those studies. Rows marked
`approximate_missing_abundance_rows` require the abundance table to resolve.

The inner validation split is global. Any unresolved missing row changes its
permutation and can change **every study's** inner training mean, including
studies whose own candidate rows match. Accordingly every
`reference_lambda_inner` is an approximation, and none is a saved fitted
`depth_log_lambda` value. The old `sec331_rootdepth` configs omit
`rarefy_frac` and therefore model raw `number_reads`, about 1,000 times the
scale shown here. The HMC input count table is also unavailable locally, so
HMC rates cannot be reconstructed here.

The CSV also includes observed candidate standard deviations and
variance-to-mean ratios. The Poisson law has standard deviation
`sqrt(lambda_s)`; these columns help assess how much the within-study depth
spread exceeds that law.

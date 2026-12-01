# Leave-one-seed-out selection robustness

Each of five held-out seeds is omitted in turn. The arm with the lowest mean prior-generative Bray–Curtis energy on the other four seeds is selected, then evaluated on the omitted seed. The full-data choice uses all five seeds and is shown only as a reference. Lower Bray–Curtis energy is better.

Of 20 cohort × Gaussian-family covariance selections, 13 have the same choice in all five leave-one-seed-out folds as in the full-data table.

## Selection across all 23 main arms

| Cohort | Full-data choice | LOO choices (s0–s4) | LOO BC | Fixed DTM BC | Paired Δ ± 95% t half-width |
|---|---|---|---:|---:|---:|
| cMD-4 | PLNTREE:full | PLNTREE:full, PLNTREE:full, PLNTREE:full, PLNTREE:full, PLNTREE:full | 0.01724 | 0.02006 | -0.00282 ± 0.00216 |
| cMD-10 | PLNTREE:full | PLNTREE:full, PLNTREE:lowrank, PLNTREE:diag, PLNTREE:full, PLNTREE:full | 0.01989 | 0.01731 | +0.00259 ± 0.00738 |
| Disease | DTM | PLNTREE:lowrank, DTM, DTM, DTM, DTM | 0.02970 | 0.02704 | +0.00266 ± 0.00739 |
| Healthy | PLNTREE:lowrank | PLNTREE:lowrank, PLNTREE:lowrank, PLNTREE:lowrank, PLNTREE:lowrank, PLNTREE:lowrank | 0.02179 | 0.02764 | -0.00585 ± 0.00493 |
| HMC | DTM | DTM, DTM, DTM, DTM, DTM | 0.02021 | 0.02021 | +0.00000 ± 0.00000 |

The family choice is stable for cMD-4 (PLN–Tree), Healthy (PLN–Tree), and HMC (DTM). cMD-10 always selects PLN–Tree but changes its covariance arm across folds. Disease selects DTM in four folds and PLN–Tree in one.

## Covariance selection examples

- cMD-10 PLNTREE: full-data PLNTREE:full; LOO choices PLNTREE:full, PLNTREE:lowrank, PLNTREE:diag, PLNTREE:full, PLNTREE:full; LOO BC 0.01989 versus fixed diagonal 0.01754; paired Δ +0.00235 ± 0.00589.
- Disease PLNTREE: full-data PLNTREE:lowrank; LOO choices PLNTREE:lowrank, PLNTREE:lowrank, PLNTREE:lowrank, PLNTREE:lowrank, PLNTREE:diag; LOO BC 0.03130 versus fixed diagonal 0.03107; paired Δ +0.00023 ± 0.01128.
- cMD-10 LTN: full-data LTN:glasso10; LOO choices LTN:glasso10, LTN:glasso10, LTN:glasso10, LTN:glasso10, LTN:full; LOO BC 0.07809 versus fixed diagonal 0.08650; paired Δ -0.00840 ± 0.00258.
- Disease LTN: full-data LTN:glasso1; LOO choices LTN:glasso1, LTN:glasso10, LTN:glasso10, LTN:glasso10, LTN:glasso1; LOO BC 0.10145 versus fixed diagonal 0.11215; paired Δ -0.01070 ± 0.00086.
- Healthy LTN: full-data LTN:glasso1; LOO choices LTN:glasso1, LTN:glasso1, LTN:glasso1, LTN:glasso1, LTN:glasso1; LOO BC 0.10499 versus fixed diagonal 0.11744; paired Δ -0.01246 ± 0.00116.

The cMD-10 PLN–Tree full-covariance minimum in the thesis table is sensitive to which seeds select the arm. Its LOO result does not establish that diagonal covariance is better: the paired interval crosses zero. LTN's selected covariance yields lower LOO Bray–Curtis energy than diagonal covariance for cMD-10, Disease, and Healthy.

## Interpretation limits

- The five omitted-seed evaluations share overlapping training samples and a fixed feature space. The paired t half-widths describe seed variation; they are not a fully nested validation interval.
- Arms were fit to the same cohort and scored on matched splits within each seed. This analysis tests selection stability across seeds. It does not estimate performance on unseen studies.
- The LOO selections use prior Bray–Curtis only. They do not select for richness, MMD, covariance fidelity, or latent quality.

## Reproduce

`python3 experiments/holdout_selection_robustness.py`

Inputs: `outputs/holdout/s0` through `s4`, `sec331_100k`, `metrics_paper_test.json`. Outputs: `selection_covariance.csv`, `selection_all_arms.csv`, and `selection_folds.csv` in this directory.

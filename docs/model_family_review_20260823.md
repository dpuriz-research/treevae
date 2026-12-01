# LTN versus DM/DTM review — 2026-08-23

## Bottom line

The strongest explanation for LTN's sparsity failure is **missing conditional
overdispersion and boundary mass at tree splits**. The LTN abundance likelihood
uses Binomial/Multinomial conditional variance at a synthetic depth of 100,000;
real samples frequently put an internal split at all-left, all-right, or empty.
The DTM's Beta-Binomial layer assigns substantial probability to those events
and can vary its concentration with the sample latent. That produces sparse,
highly variable compositions without asking an auxiliary gate to manufacture
the zeros.

There were real implementation incongruences, including one consequential
historical scaling bug, but repaired and oracle experiments show that they are
not the complete explanation for the remaining gap.

If one conjugate DM-family model must be chosen, use **neural DTM (`dm_tree`)**
with `mhattn`, `uz_kwargs.n_ctx=4`, plain `elbo`, and `free_bits=0.25`. This is a
pragmatic performance/capacity choice. The current evidence does **not** show a
reliable benefit from biological phylogeny itself.

## What is and is not a bug

### Confirmed historical incongruences

1. **The tree likelihood used to average over active nodes.** The exact
   tree-binomial factorization is a sum. Averaging weakened LTN reconstruction by
   roughly 40–130× relative to KL, effectively multiplying beta by the number of
   active nodes. DTM was repaired to use the same exact sum. This can explain old
   checkpoints, but not repaired comparisons.
2. **The original `tree` decoder was a point decoder, not a full conditional
   logistic-tree-normal.** It generated `psi = mu(z)` with effective rank capped
   by the low-dimensional latent. Current `tree` supports and now defaults to a
   stochastic `psi` residual, while checkpoint introspection preserves legacy
   reload behavior.
3. **The legacy zero-inflation objective and generator were not the same
   probability model.** Training added a taxon-wise presence auxiliary to the
   abundance likelihood, while generation sampled a mask and renormalized. The
   default learned gate was also batch-only. A decoder-conditioned gate plus
   exact masked-multinomial marginal is now available for small K.
4. **Single-batch runs could receive an inappropriate global random mask.** That
   made some unconditional studies pathological; disabling it repaired those
   cells.

These points validate the suspicion that the implementation did not always
match the intended LTN. They should be treated as version boundaries when old
results are interpreted.

### Evidence against the tree transform being broken

The diagnosis notebook's exact-tree checks recovered proportions after the
forward/inverse transform to about 2.5e-5–6.5e-5 and matched the flat
multinomial kernel to about 0.03–0.06 at log-likelihood magnitudes near 1e5.
Decoding a sample's own empirical psi gave h² = 0. The active numerical test also
checks LTN against SciPy node by node and verifies DTM converges to LTN as Beta
concentration tends to infinity. The tree transform and the repaired summed
likelihood are therefore not credible remaining culprits.

## Why conditional overdispersion is the convincing causal result

The `ltn_diagnosis.ipynb` fix ladder separates decoder covariance, inference,
and likelihood family:

| experiment | baseline LTN | LTN + node kappa | DTM | DM |
|---|---:|---:|---:|---:|
| simulated LTN | 0.243 | 0.0257 | 0.0135 | 0.173 |
| simulated DTM | 0.2467 | 0.00075 | 0.00041 | 0.00628 |
| combined4, one run | 0.25329 | 0.11770 | 0.02339 | 0.01888 |
| combined4, four seeds | 0.25545 ± 0.00139 | 0.09955 ± 0.02027 | 0.00915 ± 0.00834 | 0.00798 ± 0.00640 |

The node-kappa arm changes only the split likelihood from Binomial to
Beta-Binomial with one global concentration per node. On simulated DTM it gains
about two orders of magnitude immediately. On combined4 it improves LTN by
roughly 2.6–3.3×, while DTM closes the remaining order of magnitude by decoding
both Beta shapes from `z`. This is much more diagnostic than another architecture
or gate sweep: the intervention directly adds the type of variability that the
data exhibit.

The empirical split pattern agrees. Across cohorts, about 10–31% of node/sample
observations are all-left, all-right, or empty. Logistic-normal/Binomial models
underproduce these boundary events by roughly 3.7–5.5×, while many empirical
Beta fits are U-shaped. Beta-Binomial sampling naturally creates this mass.

By contrast, diagonal, low-rank, full, Student-t, and oracle-MVN psi variants did
not consistently close the gap. On combined4 the Gaussian/Student arms stayed
near h² 0.25–0.26. An oracle full-MVN result ranged from excellent to poor across
cohort, prevalence, and discriminator choices; per-batch moment-matched MVNs
still missed joint shape. Cross-node covariance is therefore not the missing
ingredient supported by these results.

## Secondary problem: inference and the prior hole

Legacy point-LTN posteriors had q(u) standard deviations around 0.014–0.024 and
KL near 50 against reconstruction terms around 1e5, whereas DTM posteriors were
around 0.55. Sampling from the aggregate posterior instead of N(0,I) improved
LTN generation by 3–30×. That is a real train/generate mismatch, amplified by
the count scale and point-decoder bottleneck.

It is secondary because higher beta, alternate beta schedules, gradient-clipping
checks, learned priors, residual penalties, and covariance variants did not
reliably reproduce the improvement obtained by adding split overdispersion.
Fixing the prior hole helps generation; it does not make the Binomial conditional
family fit boundary-heavy splits.

The follow-up notebooks reinforce that distinction:

- residual `u → z` penalties shrank the residual without improving richness or
  Bray fidelity;
- linear KL warmup was the best tested schedule, but the alternatives did not
  solve sparsity;
- posterior split calibration could look respectable while prior-generated
  joint compositions remained poor;
- the repaired sample-specific gate matched marginal detection rates, yet only
  weakly recovered within-taxon/sample dependence and did not close joint
  fidelity;
- on Vatanen, adding the gate worsened node-level RMSE and coverage.

## Which DM-family model

Across the main slide table, lower h² is better:

| cohort | DM | DTM | LN | LTN |
|---|---:|---:|---:|---:|
| combined4 | 0.000226 | **0.000087** | 0.000515 | 0.000498 |
| healthy non-infant | 0.018511 | **0.002409** | 0.096290 | 0.090159 |
| disease non-infant | 0.054892 | **0.001607** | 0.100443 | 0.101374 |
| HMC de novo | 0.005034 | **0.001257** | 0.086496 | 0.087409 |
| HMC QC | **0.001233** | 0.002157 | 0.100677 | 0.108299 |
| Vatanen | 0.000000 | 0.000000 | 0.256862 | 0.250652 |
| HMP-IBDMDB | **0.000345** | 0.000830 | 0.253012 | 0.256388 |
| JieZ | **0.001945** | 0.002207 | 0.257323 | 0.257501 |
| Yachida | 0.002666 | **0.002033** | 0.257534 | 0.257485 |

DTM wins the pooled and large multi-batch cohorts that matter most for the
research question. On HMC QC, h² favors DM by only 1.75× and lies inside the
observed seed variation; MMD reverses the ordering (DTM 0.0135 versus DM 0.0146).
Single-study h² values near zero are effectively ties and should not drive the
choice.

DTM is also the more flexible abundance family: it can assign separate
concentrations to K-1 splits, while flat DM has one total concentration per
sample. The best observed conditioner was `mhattn` with `n_ctx=4`, although its
6.5× seed spread means the precise architecture ranking is not definitive.
`free_bits=0.25` is recommended because it keeps the batch-corrected latent live
without a measured fidelity penalty. Plain ELBO is preferable for fidelity;
the MrVI residual penalty often cost 3–12× on many-batch cohorts.

## Does phylogeny help?

Not convincingly. The cleanest matched comparisons found:

- DM and DTM were effectively tied on the caterpillar/tree-free control;
- 6 of 8 cohort-level DM–DTM differences were inside the measured 6.5× DTM seed
  spread and directions were mixed;
- real phylogeny versus permuted-tip/topology controls did not yield a stable
  advantage;
- LN significantly beat LTN on HMC in one comparison (p = 1.3e-10), while the
  other LN/LTN comparisons were not significant.

Thus, DTM's advantage should be credited to flexible local overdispersion and
parameterization, not to demonstrated biological information in the phylogeny.
Use DTM because it is robust and expressive; do not claim that the tree itself
improved fidelity from these experiments.

## Interpretation cautions

- h² is noisy at the very small values reached by DM/DTM. Report seed intervals
  and MMD alongside point rankings.
- One Vatanen follow-up comparison did not reuse the same real evaluation sample
  across runs and should not be treated as a direct head-to-head result.
- The combined4 playground used K=10, depth=500, and a restricted age/batch
  subset. It is mechanistic evidence, not the final full-cohort benchmark.
- Old checkpoints span multiple LTN definitions and likelihood scalings. Record
  whether the checkpoint has stochastic psi weights and whether it predates the
  summed tree-likelihood repair.

## Sources reviewed

- `docs/slides.pdf`, `docs/slides.tex`, and `docs/slides_detailed.tex`
- `docs/model_summary.pdf`, `docs/model_summary.tex`, and
  `docs/model_summary.log`
- `combined4_treeratio_ltn_playground.ipynb`
- `combined4_treeratio_ltn_followups.ipynb`
- `ltn_diagnosis.ipynb`
- active likelihood, loader, model, and numerical test implementations

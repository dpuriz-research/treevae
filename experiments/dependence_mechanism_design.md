# Why do DM/DTM compete with LTN in prior generation?

Score 60 existing full-healthy checkpoints: three families, study conditioning
on/off, neural decoder on/off, and training/split seeds 0–4. No checkpoint
weights or official scores change. All fits use the same 7,433 samples,
36 studies, 137 taxa, 100k count targets, and learned Gaussian prior family.

Diagnostics use 500 generated samples per study and a 300-row metric cap.
They retain the original held-out identities and real-data MMD bandwidths.
All 36 studies are scored equally; the eight largest training studies are
also summarized separately to check the influence of small test populations.

1. Decompose covariance error into generated/real covariance norm ratio and
   directional alignment, in proportions and CLR features. Compare to the
   study's empirical training-row generator and independent column permutation
   followed by normalization. Permutation plus normalization is a reference,
   not an exact independence distribution on the simplex.
2. Translate generated CLR features to the real test mean without changing
   their covariance. Compare before/after empirical Gaussian-kernel V-statistics.
   This test-informed feature diagnostic is not a fitted generative model.
3. Rank-normalize both feature samples to identical empirical coordinate
   marginals, with independent random tie-breaking repeated three times.
   The resulting kernel discrepancy is descriptive; discrete zero ties prevent
   identification of a unique population copula. No p-values are reported.
4. Substitute draws from the training aggregate posterior for prior latent U,
   LTN output residual epsilon, or their paired joint draw. Test rows are never
   encoded. These interventions diagnose prior/aggregate-posterior mismatch.
5. Remove only off-diagonal LTN residual covariance, preserving every residual
   marginal variance. This directly measures the contribution of the learned
   residual correlations to the fitted generator.
6. Estimate within-state and between-state covariance from 128 latent states
   and 32 conditional draws per state in the eight largest studies. The
   between-state estimator subtracts within-state Monte Carlo variance; it
   can have small negative eigenvalues due to simulation noise.

Separate classical references fit fixed DM concentrations and independent
per-node DTM Beta parameters by float64 multi-start likelihood optimization.
One pooled fit and separate study fits are evaluated on the same five held-out
splits. These references have neither a latent variable nor a neural fitting
stage; they are not capacity-matched VAE ablations. Optimizer diagnostics and
numerical gradient checks accompany the fits.

Version 2 uses nonnegative empirical V-statistics after test-informed feature
matching. Earlier diagnostic files are retained but excluded from collection.

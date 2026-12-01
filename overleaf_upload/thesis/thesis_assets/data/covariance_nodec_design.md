# LifeLinesDeep covariance calibration without neural generation

Twelve fits: DM, DTM, LN (GL lambda 1), LTN (GL lambda 1), seeds 0–2.

The data, observed count-depth resampling, tree, 70/30 within-study splits,
15% training validation split, 600-epoch limit, early stopping, optimizer,
and covariance specification are copied from the corresponding LifeLinesDeep
no-study-map pilot configurations. All fits have 1,135 samples and 138 taxa.

Generation uses fixed decoder links and no study-residual map. The neural
encoder is retained for training/inference. The Gaussian prior has a learned
mean and diagonal variance, so the fixed-link model can fit its location and
scale. Free bits are zero, as required for this prior. This is a nonneural
generation comparison across four families; it does not isolate the effect of
removing the neural decoder relative to the older pilot, whose prior was
standard Normal, whose latent dimension was 12, and whose DM/DTM fits used
free bits 0.25. Nonneural latents have 138 coordinates (DM/LN) or 137 (DTM/LTN).

The scorer uses single-thread CPU generation with scoring seed 0, a minimum
of 200 generated samples, and the original pilot's off-diagonal covariance
Frobenius distance on count-normalized compositions. It also scores prior BC,
richness MSE and separately averaged RMSE, and Gaussian CLR-MMD squared.
Training rows with independently permuted columns and renormalization,
unaltered training rows, and zero covariance are reference baselines.
All three per-seed references are checked against the original pilot files.

Both job arrays completed with exit status 0. The Covariance Fidelity frame
was temporarily omitted while the fits ran. It is restored with the completed
nonneural results following the user's request to update the deck. The
frozen `overleaf_upload_snapshot_no_covariance_20261108.zip` preserves the
earlier requested export; automatic document refreshes do not overwrite it.

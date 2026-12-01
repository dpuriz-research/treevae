# Speaking plan

Adapted from the thesis motivation and research question. Twelve main slides, 18.5 minutes plus a 1.5-minute buffer.

1. Title (0.5 min): We consider two interrelated problems: representing held-out data points and improving generative fidelity under prior sampling within each batch.

2. Pooling studies introduces study-specific variation (1 min): The straightforward way to address small studies is to pool them. This gives more observations, but each study also introduces its own variation.

3. Separate shared variation from study-specific variation (2 min): The shared latent state represents common variation. A study-specific residual adjusts that state before the decoder generates compositions.

4. Tree-based decoders improve prior Bray--Curtis (2 min): We first hold the hierarchy fixed and change the composition model. Compare each flat decoder with its tree-aware counterpart.

5. The prior-generation advantage also appears in HMC (1.5 min): HMC provides a second data setting: genus-level 16S counts and observed depths. The saved held-out comparison also favors tree counterparts; the new unconditional HMC scoring is separate.

6. Generate without study conditioning (2 min): Next remove study conditioning. The full healthy cohort is useful for examining generation when disease heterogeneity is reduced.

7. The neural decoder helps on the full healthy cohort (2 min): Then remove the neural latent-to-mean map. Sampling is still possible, but the matched full-healthy comparison shows worse abundance, richness and CLR fit. Latent dimensions differ.

8. Generation and reconstruction respond differently to output noise (1.5 min): Removing Gaussian output noise asks a different question from removing the neural map. Generation and reconstruction need separate checks.

9. Count depth is part of the generative model (1.5 min): For cMD we do not have reliable absolute counts. Count depth therefore needs to be examined as part of the observation model.

10. Hard thresholds directly control sparsity (2 min): Hard probability thresholds remove small generated probabilities and renormalize. This directly changes sparsity without retraining.

11. For LTN, different metrics favor different depth--cutoff choices (1.5 min): The best tested candidate depends on the metric. The richness candidate is scoped to this fixed-depth grid, not a biological or global optimum.

12. What we learn about the generative structure (1 min): Tree geometry, neural decoding and the observation rule each affect generation. Evaluate abundance, richness and dependence separately.

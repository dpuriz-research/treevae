# LTN phylogeny versus randomized tree labels

Requested 2026-11-07: compare LTN prior generation using its phylogenetic tree
with a random-tree control. This experiment does not change the decoder noise
or unconditional-generation experiments being run separately.

- Four cMD cohorts: combined4, combined10, disease_nonnewborn,
  healthy_nonnewborn.
- Five paired training and stratified 70/30 split seeds (0–4).
- Phylogenetic labels versus a uniform tip-label permutation of the same
  tree, with tree seeds 10000–10004. Thus there are 40 fits. Tree shape,
  internal split cardinalities and node branch lengths are preserved.
- Fixed existing Table-3 LTN specifications from `gen_cmd_uncond.TABLE3`:
  GL100 (combined4), GL10 (combined10), GL1 (disease and healthy).
  All retain `mhattn`, standard Normal u prior, stochastic Gaussian output
  residual, count sampling, gate off, 100,000 reads, and original training
  schedules. No hyperparameter search is added for either arm.
- The data loader and taxa selection are identical within each pair. Tree
  relabeling happens in model masks, after data loading. Both arms initialize
  their decoder bias with empirical split means from their own masks and
  training rows. All checkpoints and scores go to a separate run root.

Prior-only scoring uses existing implementations: Bray–Curtis energy,
batch-mean richness RMSE, off-diagonal covariance distance, and Gaussian
MMD² in CLR and proportion spaces. Test data are never encoded. Prior
draws per study: max(test study size, 200); pairwise metrics capped at 500;
minimum test study size 15. All studies have equal weight. Bandwidths are
shared within a pair because they depend only on real held-out data.

`summarize_randtree.py` refuses missing scores and checks matched real-data
sizes and kernel bandwidths. It writes per-run scores, paired deltas
(random minus phylogenetic), and descriptive paired t intervals under
`outputs/randtree/_aggregate/`. Positive deltas favor phylogeny.

Interpretation: a label-shuffled control tests the usefulness of the biological
assignment to a fixed tree shape. It is not a draw from all possible tree
topologies. One random tree accompanies each split/training seed, so paired
replicate variation combines split, optimization and random-tree variation.
Five permutations are a small robustness experiment, not a calibrated
randomization test. Hyperparameters inherited from phylogenetic experiments
may favor that arm; this is a fixed-specification comparison.

Code:

```bash
python experiments/gen_cmd_randtree.py
# submit experiments/randtree_task.sbatch as array 0-39
python experiments/summarize_randtree.py
```

Preflight array: 62553303 (two epochs, both tree arms on combined4).
Both preflights passed. Checkpoint inspection verified identical parameter
shapes, exact mask permutation, identical holdout sidecars and matching real
scoring data. Decoder regression suite `tests/test_nodec.py` passed.

Full train-and-score array: 62553317 (40 tasks, throttle 20), completed.
Automatic paired summary: 62553324, dependent on successful completion of
the full array. Outputs: `outputs/randtree/_aggregate/README.md`,
`prior_scores.csv`, and `prior_summary.csv`.
All 40 prior score files and the paired summary are now present. Phylogenetic
labels improve Bray–Curtis in three cohorts but do not consistently improve
CLR-MMD. The subsequent generation audit found that multi-threaded CPU count
sampling can change exact Monte Carlo draws despite reseeding. These scores
are Monte Carlo estimates; the paired seed summaries should not be treated as
eliminating that additional simulation variation.

# Session request audit — updated November 8, 2026

This file maps the session's substantive requests to completed artifacts and explicitly pending sweeps.
The current main source is `thesis.tex`; it includes the new experiment prose
from `thesis_assets/new_experiments.tex`.

| Request | Result and evidence |
|---|---|
| Continue the decoder experiments and score them | All seven five-seed sweeps have complete scores: unconditional (120 fits), decoder-free (385), zero output residual (105), direct compositions (105 existing checkpoints), randomized tree labels (40), depth reruns (8,080), and high fixed depths (480). The current validated snapshot has 43,125 available run/scoring-condition records from 129,295 main-sweep JSON files; incomplete records are excluded from printed cells. |
| Report the likelihood-sweep settings | Main methods and implementation details state fixed 100,000-read cMD pseudo-counts, six likelihoods, maps and covariance choices, stratified 70/30 held-out splits, five seeds, network dimensions, ELBO/KL settings and training schedule. Per-run configurations and hashes are recorded in `thesis_assets/data/new_results_per_seed.csv`. Older covariance/map rankings were selected on reported test means and are labelled exploratory. |
| Check whether the thesis conclusions are correct | Numerical consistency and experimental scope are documented in the score supplements. Original author conclusions remain unchanged; the later request replaces AI-added interpretations and clarifications with TODOs. |
| Run a simple random-tree comparison for LTN prior generation | Forty completed paired fits compare phylogenetic labels with shuffled tip labels at fixed topology/branch lengths. See `new_randtree.tex` and the paired contrast CSV. Phylogenetic labels improve mean BC on three of four cohorts, but do not consistently improve CLR-MMD. This is a label-randomization control; arbitrary random tree topologies and a formal permutation test were not run. |
| Report running jobs, scope, finished results and what is missing | The integrated cMD sweeps, original full-healthy LTN comparison, 40-fit HMC comparison, 40-fit nonneural tree control, and 12-fit nonneural covariance pilot are scored. The additional full-healthy conditioning/decoder/sampling factorial is still running; current coverage is in `full_healthy_factorial_status.json`. |
| Assess whether LTN needs a neural network or a separate z space | The retained equation gives the unconditional LTN generator as one Gaussian in tree-log-odds coordinates followed by the tree inverse and count draw. Its generation needs no neural network; fitting still uses a neural encoder, and pooled conditioned arms retain a study map. In the older three-study controls the latent expands from 16 to 139 (full healthy: 16 to 136), so this is not a fixed-capacity network ablation. The separate 135-fit no-study-map covariance pilot is now included, with neural decoders and a 12-dimensional latent retained. |
| Compare 100k with observed/scaled count depths | The expanded sweep and matched LTN audit distinguish full library depth, smooth-floor scaled depth, fixed 100k and generation-time Poisson laws. The matched audit uses identical held-out identities, shared within-pair MMD bandwidths and one CPU thread. Scaled depth lowers all four cohort mean BC values and every paired richness MSE, against each arm's own resampled target. Full library sizes are not original taxon-specific observed counts; no biological optimum follows from this comparison. |
| Double-check the work and thresholding experiment | Source scores, seeds, held-out splits, aggregation, threshold units and MSE/root identities were audited. The main analysis uses fixed probability cutoffs, identical at every depth and for every family. The earlier nominal-read control is retained separately in the appendix; its PLN cutoffs use nominal training depth. Coverage CSVs explicitly include pending conditions in the current extension. Hard-zero, renormalization and surviving-ratio checks pass. |
| Move thresholding into the main root-count analysis and retain every axis | The main root-count analysis reports 4 depths × 6 cutoff settings × 6 decoders, with all 4 cohort columns, both evaluation modes, all 5 seeds and both richness scales. Fixed cutoffs are 10^-6, 10^-5, 10^-4, 10^-3 and 10^-2, plus no cutoff: 2,880 planned conditions on 480 checkpoints. The policy extension adds observed/scaled/batch-wide Poisson across all 404 settings: 36,360 planned conditions. All thirteen new tables use the original cohort-column, stacked-metric, shaded and ruled style. Individual dataset/map settings and all no-study-map covariance specifications are shown separately. |
| Update research presentation | Twelve main slides, planned for 18.25 minutes: Motivation from the thesis, brief EDA, model/evaluation, decoder comparisons, completed nonneural covariance calibration, HMC, conditioning/decoder controls, sampling, and one depth/threshold slide. Original Madrid template; short author-year citations beside relevant content; no bottom source lines. Backups include the DM latent mixture and full math. Pending five-seed groups remain dashed. |
| Update available thesis tables and dash running cells | `new_threshold.tex` and `new_root_probability.tex` show every requested axis. Every printed cell requires all five seeds and all suites; partial records remain flagged in CSV. Refreshes rebuild the package after scoring arrays finish. |
| Full 36-study healthy comparison | Complete: 30 reused neural standard-prior references and ten new matched LTN neural/nonneural fits. Full five-seed held-out scoring is included for all 40 arms/seeds; cohort is 7,433 samples, 36 studies, 137 taxa. |
| Full 36-study conditioning × neural decoder comparison | Additional matched factorial: 110 valid five-seed evaluation tasks, with a common learned Gaussian prior family; 100 new fits and ten reused fits. The 170 planned score cells include output/count-noise controls. The six-decoder presentation panels and appendix tables fill only complete five-seed groups. |
| Covariance fidelity without a neural decoder | Complete: 12 LifeLinesDeep fits across DM, DTM, LN and LTN, seeds 0–2. No neural generation map; a learned diagonal Gaussian latent remains. All three reference baselines match the original pilot. Results are in `new_covariance_nodec.tex`, and the completed covariance figure is restored to the deck. |
| Remove logs from the main directory | Root logs were moved to `logs/root_cleanup_20261107/`; rebuild logs stay in `logs/`. LaTeX build artifacts stay under `outputs/_audit/overleaf_build_20261107/`. |
| Add all available new results to overleaf_upload and validate the old results | Thirteen new tables and full per-seed/configuration supplements are included. In addition to the seven sweeps, all 135 completed no-study-map covariance pilot files are audited and included with their correct three-seed protocol. All 300 legacy internal consistency checks pass. Every supplied number in all 58 original table source files is preserved. |
| Report richness MSE and also retain/report RMSE | The twelve new generation tables report both scales, with separately recomputed intervals; CSVs retain both prior and posterior metrics. The covariance-only pilot has no richness scores. Original richness RMSE values are restored verbatim. Exact older MSE cannot be recovered without original squared-error inputs and is explicitly identified as unavailable, rather than replaced by squared rounded RMSE. |
| Preserve the thesis prose/source and explain the reduced line count | Original author prose, abstract and captions are preserved. At the author's subsequent request, 37 identified AI prose blocks and 13 AI narrative captions were replaced by TODOs. Numerical table bodies and existing display equations are unchanged. Audits: `source_preservation_audit.json` and `ai_prose_removal_audit.json`. |
| Supply a command to sync the thesis back locally | Run the command below on the local machine from the microbiome project folder. Matching local files are overwritten; local-only files are retained. |

```bash
rsync -avzP --timeout=120 \
  dpurizhansky@midway3.rcc.uchicago.edu:/scratch/midway3/dpurizhansky/microbiome/overleaf_upload/ \
  ./overleaf_upload/
```

## Outstanding source-data limitation

The old DSI score files remain unavailable locally. The existing tables have
been checked against one another, but their original fits cannot yet be
independently reproduced from raw scores or exactly converted to MSE.
This is the remaining incomplete portion of the requested validation/MSE
conversion. Useful recovery inputs are `outputs/holdout/_aggregate/holdout_scores*.csv`,
per-seed `metrics_paper_test*.json`, or aggregate score JSON with squared-error
means/standard deviations and seed counts. Covariance/MMD source files would
enable independent validation of the other old metric panels. Checkpoints
are unnecessary for restoring the old table numbers.

The raw score availability, source hashes, original-table checks and final
compilation checks are documented in the data directory. Biological
validation and a trained model with neither a latent variable nor a neural
fitting stage are not established by these experiments.

## Latest document review

- The 37 full result tables are in the appendix; Tables 1–2 remain in the main text, alongside three result plots.
- Four formerly unreferenced held-out controls are now included.
- Author main prose is preserved; no new neural/unconditional discussion was added.
- Captions are minimal; common table rules, shading and spacing are checked.
- Completed historical HMC results and all eight new five-seed HMC groups are included.
- Main deck: 12 slides, eight with plots; full math is in the backup.
- The full healthy factorial remains in progress; unfinished groups are dashed.

See `thesis_assets/data/document_review_validation.json`, `hmc_unconditional_status.json`, and `full_healthy_factorial_status.json`.

The HMC gate passed after document review; training `62619113` and scoring `62619114` subsequently completed.

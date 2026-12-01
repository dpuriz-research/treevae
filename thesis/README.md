# Thesis and presentation update

Snapshot: 2026-11-08T07:26:38.668060+00:00. Set `thesis.tex` as the main document, using pdfLaTeX and BibTeX.
The project includes its figures, tables, bibliography, score supplements and slide source.
The independent presentation project is in `../presentation/`.

## Thesis editorial state

Tables 1–2 remain in the dataset/cohort prose. Full experimental tables remain
in the appendix; bracketed TODOs link to them. Original main prose is preserved.
The full 36-study factorial compares study conditioning and neural decoding for
DM, DTM, LN, LTN, PLN and PLN–Tree, using a common Gaussian prior family.
PLN–Tree nonneural arms are N/A. A hundred missing fits are queued; ten matched
LTN fits are reused. Sampling controls use the same conditioned neural checkpoints.
Incomplete five-seed cells are dashes and update after scoring.

The presentation uses the thesis title, Motivation wording, and bibliography.
Its 12 main slides are planned for 18.25 minutes. Gaussian CLR-MMD² and BC appear
side by side; one main slide covers depth/thresholding. Detailed math and the
fixed-depth grid are backups. Tree-shuffling results remain in thesis only.

## Available results and running sweeps

Fourteen new result tables (including the pending HMC comparison) use the original shaded cohort columns, stacked metrics,
booktabs and gray row separators. Every printed cell requires five seeds and all
scoring suites. **Dashes mean incomplete coverage; they are not zero scores.**
The no-study-map covariance pilot uses its separate three-seed protocol.

- Unconditional generation: 120 fits; decoder-free: 385; zero output residual: 105.
- Direct compositions: the same 105 zero-residual checkpoints rescored.
- Phylogenetic versus shuffled-tip LTN: 40 fits.
- No-study-map covariance pilot: 135 fits across all 45 settings.
- Expanded baseline depth sensitivity: 8,080 fits, 404 source settings under four policies.
- Matched fixed-100k/scaled LTN audit: 40 prior evaluations.
- High fixed-depth thresholds: 480 checkpoints, 4 depths × 6 cutoff settings ×
  6 decoders × 4 cohorts × 5 seeds; **2,880/2,880 complete conditions**.
- Full observed/scaled/batch-wide-Poisson threshold extension: 404 settings ×
  3 policies × 5 seeds × 6 cutoff settings;
  **36,360/36,360 complete conditions** on 6,060 fitted checkpoints.

Cutoffs are fixed probabilities: no cutoff, 10^-6, 10^-5, 10^-4, 10^-3 and 10^-2.
Probabilities below the cutoff are set to zero and survivors renormalized before
count sampling. The largest entries survive if all would otherwise be removed.
Training and real targets are unchanged. Scaled observed uses R/1000 with the
existing smooth 10,000-read floor; batch-wide Poisson is fitted on scaled data.
The earlier nominal-read thresholds remain a separate appendix control.

The main root-count tables retain all decoder/depth-policy/cutoff/cohort axes,
both evaluation modes and both richness scales. The full 404-setting extension
is retained in CSV; the printed policy table pins its stated root-comparison
specifications. Tables fill as complete five-seed cells become available.
Refresh jobs are scheduled after the scoring arrays finish; running and failed
cells stay dashed until all required scores validate.

## Richness and validation

New generation tables report **MSE (squared taxa) and RMSE (taxa)**. They are
computed per replicate and averaged separately. Averaged RMSE is not squared to
invent MSE. Prior richness compares study means; posterior richness compares
sample-specific replicates. The covariance-only pilot did not score richness.

This snapshot contains 43,125 available run/scoring-condition records,
43,125 with all suites complete, from 129,295 validated main-sweep score
files, plus 135 covariance-pilot files. Partial records remain in the CSV with
explicit coverage flags and per-metric counts; they do not enter printed cells.
Checks cover seeds, splits, test-row counts, metric versions, per-replicate
MSE/RMSE identities, source hashes and table aggregation. The final report is
`thesis_assets/data/package_validation.json`.

The original abstract and main prose are preserved. cMD values in all 58 original
table source files are unchanged; HMC experimental values are masked and
captions are minimal. The older supplied snapshot
passes 300 internal checks. **Original DSI score files remain unavailable:**
those older fits were not independently reproduced, and exact legacy MSE is
unavailable in 24 table files. Original RMSE remains. Missing inputs are the
original per-seed `metrics_paper_test*.json` (or aggregates with squared-error
means and seed counts); covariance/MMD source files enable the other checks.

Full tables have been moved to the appendix. The earlier cleanup removed 12
inactive table bodies and extracted the historical branch. The complete original is archived
in `source_archive/thesis_before_results_update.txt`; the repository backup is
`outputs/_audit/overleaf_before_update_20261107/`. Added discussion is TODOs. Exact comparison verifies original main-prose preservation.

## Supplements and reproduction

- `thesis_assets/data/new_results_per_seed.csv`: every available configuration,
  seed, generation/reconstruction/predictability score and completeness flag.
- `new_results_summary.csv`: per-configuration means, SDs and per-metric counts.
- `new_results_paired_contrasts.csv`: 74,211 matched metric comparisons;
  descriptive five-pair intervals, unadjusted for multiple comparisons.
- `new_results_coverage.csv` and `new_results_provenance.json`: suites and source hashes.
- `depth_probability_coverage.csv`, `root_probability_coverage.csv` and their
  design JSONs: complete planned grids, including missing conditions.
- `depth_probability_overview.csv`: only fully scored family/cutoff aggregates.
- `noz_mini_*.csv`, `noz_mini_validation.json`: all three-seed covariance-pilot results.
- `ltn_matched_depth_per_seed.csv`: the single-threaded audit with shared bandwidths.
- `source_preservation_audit.json`, `existing_results_validation.json`: source/legacy checks.
- `../presentation/presentation_assets/data/`: plotting data and provenance; 17 main slides plus backups.
- `SESSION_REQUEST_AUDIT.md`: request-by-request evidence and remaining limits.

Paths above without a directory prefix are under `thesis_assets/data/`.
In the repository, `experiments/refresh_research_artifacts.sh` collects validated
available scores, rebuilds tables and plots, compiles thesis/slides, checks the
package, and refreshes both ZIPs. It uses a shared lock for concurrent triggers.
`experiments/validate_overleaf_package.py --allow-pending --archive` checks this
snapshot. Omit `--allow-pending` only after all sweeps finish.

Older test-selected configuration rankings and the current best-combination
ranking are exploratory. Each depth policy evaluates its own resampled targets;
cross-policy scores do not identify biological optimality. Biological correction
and a model with neither latent variables nor neural fitting are not established.

## Full healthy-cohort extension

The new unconditional comparison uses all 7,433 samples, 36 studies and 137 taxa.
It reuses 30 completed standard-prior neural references and adds ten LTN fits:
neural and nonneural generators with the same learned Gaussian prior family,
GL lambda 1 output covariance, fixed 100,000 reads, and split/training seeds 0–4.
Neural and nonneural effective latent dimensions are 16 and 136, respectively.
The new table is `thesis_assets/new_healthy_unconditional.tex`; unfinished groups
are dashes. `healthy_full_status.json` and `healthy_full_jobs.tsv` in the data
folder give live coverage and job IDs; per-seed, summary, paired-contrast and
provenance files use the `healthy_full_` prefix. Refreshes update the thesis and
presentation after scoring finishes. Original author prose is preserved. Added discussion remains TODOs; captions are minimal. cMD table bodies are
preserved; HMC experimental cells are dashes.

Slides retain the original Madrid template and 17 main frames. References appear
on each slide in black text. The depth/cutoff heatmaps leave missing or
below-one-expected-read combinations white; 1k and 100k rows are explicit.

## Size-limited Overleaf project

This folder is a self-contained thesis project. Set `thesis.tex` as the main file.
Large score supplements under `thesis_assets/data/` use lossless gzip compression
(`.csv.gz` or `.json.gz`). They are included for reference and are not needed by
LaTeX. Decompress outside this upload folder when analyzing them. The size manifest
records uncompressed byte counts and SHA256 values. Full processing copies remain
in the repository under `outputs/thesis_supplements/data/`.

## Current revision

Tables 1–2 remain with the dataset/cohort descriptions in the main text. The
remaining 34 tables are in the appendix, including the completed 40-fit
nonneural tree-label control. Added TODOs use bracketed instructions and table
references, matching the author's other placeholders. Existing HMC snapshots
are restored; the new unconditional HMC table requires all five seeds per group.
The talk has 12 main slides and six backups, with an 18.5-minute speaking plan
that follows the motivation and research question in the thesis. Lower-priority
sweeps and tree-shuffling results are omitted from the talk and retained here.

# CLAUDE.md — microbiome generative models, conditioned on batch

## Overview
Generative models for microbiome relative-abundance data, built from first
principles and compared on identical cohorts/trees/splits.

**Every model has exactly ONE modelled covariate: `s_n` = the study / sequencing
batch.** It enters MrVI-style — the encoder is FiLM-conditioned on the batch, the
decoder is covariate-free, and the batch effect travels through a **cross-attention
u→z residual**. So `u` is the batch-corrected latent *by construction* and `z` is
the batch-specific one. Phenotype columns (disease, age_category, country, …) are
carried through as **metadata only**: the dashboard colours, filters and scores by
them; no model ever conditions on them.

Two objectives are supported side by side (`loss_mode`): the plain **ELBO**, and
**ELBO + the MrVI latent-deviation penalty** on the covariate residual.

The prior six-model project, and the retired second-step batch-correction
implementation, live in `archive/` (gitignored).

## Pipeline at a glance
```
relative_abundance ─(stool + tree-reachable taxa + prevalence≥15%)─► K taxa
       │                                                                │
       ▼                                                                ▼
 Multinomial(depth=100k) → counts        phylogenetic tree → prune → binary (K−1 nodes)
       │                                                                │
       └────────────► tree-ratio transform ψ̂ (per node log-odds) ◄──────┘
                                   │
   encoder q(u | ψ̂, s)  ──► u          BATCH-CORRECTED (decoder can't see s)
                              │
              z = u + xattn(u, s)      the batch effect, MrVI u→z residual
                              │
                    decoder p(ψ | z)   COVARIATE-FREE
                              ↘ gate π(s) → zero-inflation (sparsity)
                                   │
   generate(batch s): u~prior/VAMP → z → ψ → inverse transform → ×mask → proportions
   batch-free view:  decode u directly (cov_free=True) — exact, no post-hoc correction
```

## The conditioning contract
This is the single most important thing to keep straight.

- **`batch_col`** (default `study_name`, HMC `project`) is the covariate `s_n`.
  `bundle["b_n"]` holds its per-sample codes and is what every model's
  `elbo(counts, s, …)` / `generate(batch_id, n, …)` is driven by.
- **`label_col`** (default `disease`) is a PHENOTYPE and is metadata only. It still
  populates `bundle["s_n"]` / `bundle["metadata"]` so evaluation and the dashboard
  can use it, but no model reads it. Do not reintroduce it as a conditioner.
- **`unconditional_sn: true`** drops covariate conditioning entirely: no u→z
  module, level-1 encoder and gate. Forced automatically when the cohort has one
  batch (the single-study cohorts), where every conditioning module would be a
  no-op.
- The **model API takes one covariate**: `elbo(counts, s=None, beta, n_train,
  subj)`, `encode(counts, s)`, `decode(z, s)` (gate only), `generate(batch_id, n,
  …, cov_free=False)`, `reconstruct(counts, s, cov_free=True)`. There is no `b`
  argument, no `re_mode`, and no `label_id`.

### Two loss modes (`loss_mode`)
`model.assemble_loss` dispatches on it; both compute `kl_z` so the diagnostics stay
comparable, only the objective differs.
- `"elbo"` — `recon + β·(kl_u + kl_subj)`
- `"elbo_mrvi"` — the above `+ β·kl_z_weight·kl_z`, with
  `kl_z = −log N(eps; 0, exp(pz_scale))`, `eps = z − z_base`. This is MrVI's own
  penalty (YosefLab/mrvi `_module.py`); `kl_z_weight=1.0` reproduces its formula
  exactly. `pz_scale` is FIXED by default (mrvi's `learn_z_u_prior_scale=False`) —
  a *learned* scale lets eps and the prior collapse to 0 together, an unbounded
  free reduction in loss that an eps/prior RATIO check cannot detect.
- `ltn_paper` has a linear mean model and no u→z residual, so `kl_z ≡ 0` and the
  two modes coincide for it; the config matrix emits it once.

### Cross-attention: `n_ctx` must be > 1
`uz_type` defaults to `"xattn1"` (single-head cross-attention over the covariate
context) for every model **except DTM** (see below); `"mhattn"` adds heads +
self-attention. **Both take `n_ctx` learned context tokens per covariate level,
and `n_ctx=1` is rejected in the constructor.** With one key token the softmax is
over a single element and is therefore identically 1, so every query receives the
same value vector and `eps` collapses to a plain additive per-batch embedding
*independent of u* — measured as `std(eps | s) == 0` exactly. That was the
original implementation and it silently made "cross-attention" a no-op.
`tests/test_uz_modules.py` asserts non-degeneracy in both directions (eps must
vary with u at fixed s, and with s at fixed u).

Extra constructor knobs for `xattn1`/`mhattn` (`n_ctx`, and `mhattn`'s own
`n_heads`/`d_head`/`n_sa_layers`) are set via a config-level `uz_kwargs` dict,
forwarded through `components.make_uz` — see `experiments/gen_configs.py`'s
`xattn_variant_matrix()` for the sweep this was built for.

**DTM's default is `mhattn` with `n_ctx=4`, not `xattn1`.** A combined4
architecture sweep (`experiments/gen_configs.py --set xattnvar`, 2026-07-29)
found `dm_tree`+`mhattn`+`n_ctx=4` at h²=0.000036, ~5x better than its best
`xattn1` config and ~10x better than the old `xattn1`-default GOLD cell. The
same sweep's LTN (`tree`) win from `mhattn` was much smaller (~1.4x) and DM/LN
were never tested, so this override is scoped to DTM only —
`gen_configs.py`'s `build()` special-cases `mspec["model"] == "dm_tree"` when no
explicit `uz`/`uz_kwargs` is passed (the arch/niid/xattnvar sweeps still pass
their own explicit `uz`, so this doesn't touch them). This is a config-generator
default only: existing GOLD checkpoints trained under the old `xattn1` default
were not retrained when this changed.

## Source (`src/`)
- `treevae/` — the model package
  - `tree.py` — tree-ratio utilities: `get_tree_taxa`, `tree_tip_families`,
    `build_synonym_map` (reconcile renamed species to tree tips),
    `load_and_prune_tree`, `build_transform_matrices`, `ltn_log_likelihood`
    (forward), `empirical_psi` (encoder feature), `tree_ratio_to_proportions`
    (inverse), `sample_counts` (rel-abundance → counts, memory-safe
    sequential Binomial), and `tree_levels` (the depth-wise decomposition
    PLN-Tree's level chain runs on).
  - `data.py` — `build_dataset()` + `TreeVAEDataset` (data + tree artifacts)
  - `model.py` — the shared scaffold (`_CovVAEBase`) plus `TreeRatioVAE` (LTN:
    tree-ratio Binomial cascade) and `FlatVAE` (LN: tree-free softmax/Multinomial).
    Also the shared ELBO pieces every variant reuses: `uz_z_and_penalty`,
    `assemble_loss`, `diag_dict`, `amortise`, `moe_shared_u`, `add_subject_re`,
    `_ZeroInflationGate`, `covariate_effect_matrix`, and the **psi-residual
    covariance family** — `_PsiResidual` (low-rank+diagonal), `DiagNodeCov`,
    `GLassoNodeCov`, dispatched by `make_psi_residual`
  - `dm.py` — `TreeDMVAE` (**DTM**, Dirichlet-tree multinomial: per-node
    Beta-Binomial), including the `free_bits` per-dimension KL floor
  - `ltn_cov.py` — `LNCovVAE` (the TREE-FREE control: the same covariance on the
    K flat logits), plus `LTNCovVAE`, now a thin back-compat shell — **the
    covariance family itself lives in `model.py`** and is reachable from plain
    `TreeRatioVAE` via `psi_cov`; see "LTN node covariance" below
  - `pln.py` — the PLN family as the papers define it: `PLNVAE` (multivariate
    Poisson log-normal on the K taxon log-rates) and `PLNTreeVAE` (arXiv
    2406.17361's level-wise Gaussian Markov chain with a Poisson root). See
    "The PLN family" below
  - `depth.py` — everything Poisson about the sequencing depth N:
    `poisson_log_prob(_sum)` (float64, cMD rows reach 4.8e8) and `PoissonTotal`,
    the scalar log-total head behind the `poisson_depth` ablation
  - `mbgan.py` — `MBGAN`: covariate-conditional WGAN-GP baseline
  - `loader.py` — `load_bundle` (config-dispatched data builder), `build_vae`
    (single construction path shared by training and checkpoint reload),
    `build_model`, `common_kwargs`, `covariate`, `is_unconditional`
- `dataset.py` — `load_and_preprocess()` (stool filter, prevalence filter,
  covariate encoding)
- `components.py` — shared NN blocks: `MLP`, `ConditionalNormalization` (FiLM),
  `AttentionBlock`, the `make_uz` conditioner family, and the count likelihoods

## Experiments (`experiments/`)
- `gen_configs.py` — inventories and validates the surviving active config
  catalog; the historical factorial generator is archived
- `gold.sbatch` — the SLURM array that runs one config per task, routing each
  model type to its own entrypoint.
- `train_treevae.py` — training entrypoint for the VAE family
- `train_mbgan.py` — the adversarial non-ELBO model
- `generate_treevae.py` — batch-conditional generation + sanity eval
- `evaluate_treevae.py` — per-batch alpha/beta diversity, plus the **batch-free
  section** (batch-corrected compositions + u ordination with batch-silhouette
  mixing scores) and a batch-effect clustering view
- `evaluate_suite.py` — the head-to-head fidelity scoreboard across runs
- `uz_penalty_plot.py` — per-batch ‖eps‖, batch×batch counterfactual distance, and
  a collapse verdict for the covariate effect
- `sparsity_analysis.py` — zero-structure fidelity, gate ON/OFF
- `perbatch_mmd.py`, `compare_treefree.py`, `evaluate_*` — the rest of the
  evaluation suite
- `score_one.py` — writes a run's `metrics.json` / `metrics_per_batch.csv`
  (equal-per-batch MMD² + RDR h²); `scoreboard.py` ranks every scored run by h²
- `build_hmc_denovo_tree.py`, `build_gtdb_tree.py` — one-time asset builders
- `thesis_runs.py` — writes `thesis_runs.tsv`, every run a thesis table draws a
  score from (derived from the renderers themselves); `evaluate_cov_frobenius.py`
  scores it — see "Covariance fidelity" below — and `evaluate_mmd.py` scores
  the same runs with MMD² ("Kernel two-sample fidelity")

## Tests (`tests/`)
Plain scripts, non-zero exit on failure — run them after touching `src/`.
- `test_models_smoke.py` — every model × loss mode × zi_mode × conditional/
  unconditional builds, runs `elbo()`, backprops, and generates (79 cases)
- `test_likelihoods.py` — numerical verification against the papers: the LTN
  tree-binomial factorisation equals the flat multinomial and matches
  `scipy.binom` node-by-node; DTM matches `scipy.betabinom` and converges to LTN
  as the Beta concentration → ∞ (in float64 — the check is catastrophic
  cancellation in float32); MB-GAN's WGAN-GP identities hold
- `test_uz_modules.py` — the cross-attention non-degeneracy contract above
- `test_depth_model.py` — the real-depth sentinels and `depth_gen="poisson"`
- `test_enc_cov.py` — `enc_cov` diag/lowrank/full against `torch.distributions`
- `test_cov_frobenius.py` — the covariance-Frobenius scorer: its noise floor
  against Monte Carlo, and that its posterior phase replays measure 1's real
  rows and reconstructions bit-for-bit on all 8 families
- `test_holdout.py` — the held-out split: stratified, disjoint, row-order
  invariant; the model is built from training rows only (gate tables, depth
  pool, VampPrior pseudo-inputs); a drifted bundle is refused at scoring time;
  every scorer reads test rows only; the seed aggregator's mean/sd
- `test_mmd.py` — the unbiased Gaussian MMD² against a brute-force U-statistic,
  ~0 under the null (where the biased estimator is not), and that it detects a
  difference in DEPENDENCE alone (same marginals, columns shuffled)
- `test_pln.py` — that PLN IS the multivariate Poisson log-normal (its
  likelihood equals K independent Poissons, and the (total, composition) route
  generation takes is the same law EXACTLY, both against `scipy.stats.poisson`)
  and that PLN-Tree IS the published level-wise model (identifiable sibling
  coordinates, root Poisson × `scipy.binom` splits, the root draw reaching the
  first split, a backward-conditioned posterior); that the `poisson_depth`
  ablation adds the log-total head and NOTHING else; and that pre-2026-09-08
  `pln`/`pln_tree` checkpoints still reload, as that ablation. Also asserts
  every PLN parameter receives gradient at step 0 — this repo has been bitten
  twice by a zero-initialised head silently cutting the path upstream of it

## Two data sources (config-dispatched via `"loader"`)
The model/tree machinery is source-agnostic; both builders return the **same bundle
dict** (`dataset, left_mask, parent_mask, node_order, taxa, b_n, n_batches, K,
n_nodes, batch_taxon_present, batch_taxon_prev, metadata`).
`treevae.loader.load_bundle(cfg, root)` dispatches on the config's optional
`"loader"` key, and every experiment script calls it:
- `"cmd"` (default) — curatedMetagenomicData via `data.build_dataset` (MetaPhlAn3
  species tree).
- `"hmc"` — Human Microbiome Compendium via `hmc.build_hmc_dataset`; `tree_mode`
  selects the tree (`"denovo"` recommended).

## Data & assets
- `curatedMetagenomicData_output/` — raw tables (`relative_abundance.parquet`,
  `sample_metadata.parquet`, `taxonomy.parquet`). **Do not delete.**
- `assets/metaphlan3_tree.nwk` — MetaPhlAn3 species tree (tip labels `k__…|s__…`)
- `assets/hmc_denovo_tree.nwk` — de-novo gg2 16S tree for HMC (see below)
- `hmc_data/` — Human Microbiome Compendium (16S). **Do not delete.** Key files:
  `taxonomic_table.csv.gz` (read counts, genus-level taxa as `kingdom.….genus`
  lineage columns, `sample`=`{project}_{srr}`), `sample_metadata.tsv` (batch =
  `project`/BioProject), `projects.csv` (`sample_type` → stool filter).
  HMC is genus-level, so the tree is built one of three ways (`tree_mode`):
  - `"denovo"` (**RECOMMENDED**) — a phylogenetically correct tree built from
    HMC's own Greengenes2 (`gg2-2022.10-cref99`) 16S reference sequences by
    `experiments/build_hmc_denovo_tree.py`. The builder picks one representative
    gg2 sequence per HMC taxon at the deepest rank present in gg2, MAFFT-aligns
    them, runs FastTree (`-nt -gtr`), and relabels tips to the HMC dot-lineages.
    **Careful NA handling:** each `…Family.NA` taxon is a distinct tip keyed by its
    full lineage and matched at family/higher — never merged; only the fully
    unclassified `NA.NA.NA.NA.NA.NA` is dropped. Built over stool taxa at
    prevalence≥0.05 → 216 tips; at prev≥0.15 K≈115. Audit map:
    `assets/hmc_eda/hmc_denovo_tree_map.csv`. Requires `mafft`+`fasttree` +
    `biopython` to rebuild; the `.nwk` asset is read-only at train time.
  - `"metaphlan"` — prune the cMD species tree to a genus-level topology. WRONG
    phylogeny for 16S; kept only for back-compat (K≈61).
  - `"taxonomy"` — build the tree from the lineage strings; keeps all ~115
    prevalent genera, no sequences needed.
  Either way: ~146k stool samples / ~388 BioProjects. The loader is two-pass and
  chunked to stay memory-safe on the 168k×4,680 table.

#### HMC cohort QC (`sample_type_exclude`, `min_depth`, `min_richness`)
The plain `sample_type="stool"` filter is a **substring match on project-level free
text**, and HMC ships no per-sample body site or depth floor, so the raw stool
cohort carries three defects the `hmc_qc` cohort (`gen_configs.py --set hmc_qc`)
cuts out. Measured 2026-08-01 on the shipped tables:
- **`sample_type_exclude`** (pass `hmc.NON_STOOL_SITE_KEYWORDS`) drops projects
  whose annotation *also* names another site or a non-in-vivo system — 41
  mixed-site (`blood and stool`, `Hypopharyngeal aspirates and stools`, `stool,
  milk, vaginal swab`) + 3 `incubated stool`. Their non-stool samples cannot be
  separated out, so the project goes. 390 → the 346 purely-`stool` projects,
  145,955 → 127,328 samples.
- **`min_depth`** — raw depth spans **1 read to 9.75M** (median 36.5k, 1st pct
  132). This matters far more than its 3.8% sample share suggests, because
  `count_depth` **resamples every row to 100k counts from its relative
  abundances**: without a floor a 12-read sample is *inflated* into a 100k-count
  observation the likelihood treats as maximally confident. `5000` is the default
  cut; `10000` costs 8.6% and is still below the cohort's 25th percentile.
- **`min_richness`** — 5% of samples have ≤3 genera detected; at K≈115 those rows
  are almost entirely structural zeros and dominate the zero-inflation gate.
  Overlaps `min_depth` but is not implied by it.
Both per-sample cuts run inside the EXISTING pass 1 (depth/richness are row-wise
functions of the chunk already in hand), so they cost no extra I/O and the
prevalence denominator is the QC-passing set.

**`min_study_samples` is applied TWICE — before and after QC.** Once is not
enough: measured on `hmc_qc`, 11 projects that clear 100 pre-QC fall under it
afterwards and two **collapse to 9 and 5 samples**, which would leave the u→z
conditioner learning per-level context tokens from a 5-sample batch. The re-cut
costs 709 samples (0.7%) and 11 batch levels. The residual inexactness is
deliberate: prevalence is computed before that re-cut, and making it exact would
need a second full pass over the 168k×4,680 table to buy a <1% shift in the
taxon-selection denominator.

**Not cut, deliberately:** `instrument` (project-constant in 380/390 projects, so
`batch_col="project"` already absorbs it — including the 8 454-GS projects),
`amplicon` region (likewise project-level), and infant/child projects (36.8% of
samples — a cohort-definition call, not QC). `library_strategy` is **constant**
(`AMPLICON` on all 168,464 rows) and can filter nothing.

### Sample / taxa selection (data.py `build_dataset`)
0. **Cohort:** stool only; optionally drop studies with `<min_study_participants`
   participants (unique `subject_id`).
1. **Tree-reachable taxa:** keep only data taxa that appear in the tree, by exact
   match *or* synonym (`build_synonym_map` recovers renames, e.g.
   `Bacteroides vulgatus`→`Phocaeicola vulgatus`). `build_synonym_map` runs over
   **all 2,047 abundance columns** (no prevalence filter), so renames are recovered
   globally; 396 tips are synonym-matched.
2. **Then most common:** apply the **15% GLOBAL prevalence** threshold
   (`min_prevalence`, over all retained samples). Genuine MAG clusters
   (`… sp. CAG:…`) stay dropped.

**Name reconciliation** — the tree tips use MetaPhlAn3-version species names while
the data uses current NCBI names. Three stages, each accepting only 1:1 matches:
(1) bracket/"Candidatus"-normalised full name; (2) globally-unique exact epithet
(genus rename); (3) **family-guarded, gender-aware** reclassification — recovers
renames whose epithet changed Latin gender (`Lactobacillus plantarum`→
`Lactiplantibacillus plantarum`) by matching on (gender-stem, family). The family
constraint is essential — a shared epithet alone is coincidence
(`Staphylococcus aureus` vs `Agromyces aureus`), not synonymy — so stage 3 never
matches across families. Strain/SGB variants that would collide with an
already-matched tip are left unmatched by design: one tip maps to one taxon.

## The GOLD matrix
`experiments/gen_configs.py` writes `configs/treevae/gold/` — cohorts × models ×
loss modes, 72 configs.

**Cohorts**
| cohort | what | batches |
|---|---|---|
| `vatanen`, `hmp_ibdmdb`, `yachida`, `jiez` | one study each | 1 → **unconditional** |
| `combined4` | those four pooled | 4 |
| `healthy_nonnewborn` | healthy, non-infant, all qualifying studies | many |
| `disease_nonnewborn` | IBD / CRC / T2D / healthy, non-infant | many |
| `hmc_denovo` | HMC 16S stool, de-novo gg2 tree | ~388 |

**Models** (`config` name → class)
| tag | model | what |
|---|---|---|
| `ltn` | `tree` / `TreeRatioVAE` | LTN — tree-ratio Binomial cascade, neural; ψ ~ N(μ(z), LLᵀ+diag(d)) |
| `dtm` | `dm_tree` / `TreeDMVAE` | Dirichlet-tree multinomial (per-node Beta-Binomial) |
| `dm` | `dm_flat` / `FlatDMVAE` | tree-free Dirichlet-Multinomial |
| `ln` | `flat` / `FlatVAE` | tree-free logistic-normal |
| `ltn_paper` | `ltn_paper` / `PaperLTN` | Wang/Mao/Ma reference (linear mean model → one config) |
| `mbgan` | `mbgan` / `MBGAN` | WGAN-GP baseline (no ELBO → one config) |

Single-study cohorts get the `elbo` config only: they are unconditional, so
`kl_z ≡ 0` and `elbo_mrvi` would be bit-identical.

## The gold-standard model
Scored on `rdr_hellinger2_equal_batch` (h², squared Hellinger between real and the
50/50 real/generated mixture; **lower is better**, 0.293 = disjoint supports).
`configs/treevae/best/` (`gen_configs.py --set best`) holds the best-known
configuration of each generative family on every cMD cohort, 21 cells:

| cohort | DTM | DM | LTN |
|---|---|---|---|
| vatanen | **0.000000** | 0.000000 | 0.255533 |
| hmp_ibdmdb | **0.000000** | 0.000490 | 0.256510 |
| yachida | **0.000503** | 0.002242 | 0.257532 |
| jiez | **0.000000** | 0.000000 | 0.257526 |
| combined4 | **0.000136** | 0.000392 | 0.000520 |
| healthy_nonnewborn | **0.000955** | 0.011520 | 0.089616 |
| disease_nonnewborn | **0.007642** | 0.011156 | 0.082003 |

**DTM wins every cohort.** The `best` set is cMD-only; on hmc_denovo the GOLD
cells say the same thing (DTM 0.00126 vs DM 0.00503, LTN 0.08741). So the
gold-standard cell is **`dm_tree` + `mhattn`/`n_ctx=4` + `elbo` +
`free_bits=0.25`**. `elbo` not `elbo_mrvi`: the MrVI penalty wins only on
combined4 and is 3-10x worse on the three many-batch cohorts.

For DM and LTN, "best" is the DEFAULT conditioner (`xattn1`) — not a tuned pick.
The combined4 arch sweep spread DM over 0.00020-0.00044 across six `uz_type`s,
which is inside that cohort's own seed spread (below), so there is nothing there
to tune on.

**Read h² differences against seed noise.** The training path is deterministic
(re-running a GOLD cell reproduces its h² exactly), so it is tempting to read
single-seed gaps as real — they usually are not. Re-seeding combined4 DTM gives
h² 0.000050-0.000326 (a 6.5x spread) and disease_nonnewborn DTM 0.001607-0.005409.
A 2-5x gap between two cells on one cohort is inside that.

### free_bits: the regularizer the GOLD cells never set
Both conjugate DM likelihoods collapse part of `u` — their overdispersion explains
the data with little per-sample latent — and the GOLD matrix leaves `free_bits` at
its 0.0 default, so every DM/DTM checkpoint has dead dimensions (DTM hmc_denovo
4/16 dead at std <= 0.09; DM 2-3 dead on all four cohorts). The u→z residual then
writes into exactly those dimensions (their z std is 6.1-9.8 vs ~1.7 for live ones).

The consequence is not cosmetic: **`u` stops being batch-corrected**. Logistic-
regression probe, balanced accuracy predicting batch from `u`, as a multiple of
chance —

| cohort | free_bits=0 | free_bits=0.25 |
|---|---|---|
| combined4 (4 batches) | 1.82x | **1.00x** |
| healthy_nonnewborn (42) | 4.13x | **1.08x** |
| disease_nonnewborn (64) | 4.75x | **1.13x** |
| hmc_denovo (390) | 19.5x | **5.5x** |

hmc_denovo is the one cohort where the fix is PARTIAL: the leak drops 3.6x
(balanced accuracy 0.050 → 0.014 against chance 0.0026) but does not reach
chance, while `z` stays batch-predictive at 0.92. With 390 levels the covariate
is far harder to absorb into the residual than at 4-64, so treat `u` there as
much-improved rather than clean.

The `free_bits` sweep itself (DTM, `--set goldstd`), h² and live latent dims:

| cohort | fb 0 | fb 0.1 | fb 0.25 | fb 0.5 |
|---|---|---|---|---|
| combined4 | 0.000087 (8/12) | 0.000251 (9/12) | 0.000136 (**12/12**) | 0.000113 (**12/12**) |
| healthy_nonnewborn | 0.002409 (12/16) | 0.000251 (15/16) | 0.000955 (**16/16**) | 0.000910 (**16/16**) |
| disease_nonnewborn | 0.001607 (13/16) | 0.004146 (14/16) | 0.007642 (**16/16**) | 0.005258 (**16/16**) |
| hmc_denovo | 0.001257 (12/16) | — | **0.001238 (16/16)** | 0.002891 (**16/16**) |

hmc_denovo is the cleanest cell: `free_bits=0.25` revives all 16 dimensions
(min posterior std 0.013 → 0.540, kl_u 8.4 → 10.8) at an h² of 0.001238 against
the baseline's 0.001257 — the same number. 0.5 is a step too far there (0.0029).

`free_bits=0.25` is the lowest swept value that revived EVERY dimension on EVERY
cohort tried, and it costs no fidelity — on the two cohorts measured across
4 seeds the arms overlap completely (combined4 0.000183±0.000133 vs
0.000222±0.000083; disease_nonnewborn 0.003914±0.001622 vs 0.004457±0.002314).
Phenotype is not lost either: disease/age_category read at chance from `u` in both
settings. `FlatDMVAE` got the knob for this (it was `TreeDMVAE`-only before), and
it works there too — healthy_nonnewborn DM goes 15/16 live → 16/16, batch-from-`u`
1.46x chance → 1.17x, h² 0.0185 → 0.0115. Every one of the 21 `best` cells trains
with a fully live latent. The sweep behind all of it is `--set goldstd`
(`configs/treevae/sweep_goldstd/`).

### Why LTN is not the gold standard
Its deficit is NOT under-dispersion — gated LTN matches the real marginals closely
on hmc_denovo (richness 33.8 vs real 31.1, mean CLR-sd ratio 1.05, per-taxon
prevalence corr 0.990). It gets the SHAPE of the cloud wrong, and it is trapped
between two failure modes (effective rank = participation ratio of the CLR PCA
spectrum; real = 18.1, DTM = 20.2):

| LTN variant | richness | eff. rank |
|---|---|---|
| gate OFF | 81.7 (2.6x real) | 8.9 |
| gate ON, `per_sample` | 33.8 | 49.6 |
| gate ON, `batch_binom` | 25.3 | 40.7 |

Ungated, ψ is a deterministic function of z, so the cloud collapses onto a
low-dimensional manifold and generates far too many taxa. **Every number in this
section was measured under the OLD deterministic default** (`psi_explicit_effects`
off); it is the diagnosis that motivated changing it — see "LTN's ψ: the default is
stochastic" below — and none of these cells has been re-run since. Any gate fixes the
richness but draws an INDEPENDENT Bernoulli per taxon, which is isotropic noise —
and it is not the *learned* gate's fault, the parameter-free `batch_binom` does the
same. DTM escapes the trade-off because the Beta-Binomial draw produces the zeros
and the dispersion jointly, correlated down the tree. Adding the paper's low-rank
ψ covariance does not help (h²~0.24, prevalence corr 0.41) — see `ltnreg_matrix()`.
Giving ψ a *full* covariance does not rescue it either — see "LTN node
covariance" below, where a graphical-lasso precision beats a diagonal one but
still lands 1.9x over real richness.

LTN also fails the conditioning contract outright. On healthy_nonnewborn (42
batches, chance 0.024) batch reads out of `u` at **0.323 balanced accuracy —
13.5x chance** — and `z` only reaches 0.339. So the encoder's FiLM conditioning
leaks the batch straight into `u` and the u→z residual adds almost nothing on top;
`u` is not batch-corrected in any useful sense. The DM family on the same cohort:
`u` 0.028 (1.2x chance) against `z` 0.778. `free_bits` does not fix this for LTN —
its latent is already fully live (16/16, kl_u 88 nats), it is just encoding the
wrong thing.

**Single-study pathology — resolved (thesis.tex, `sec:single-study`):** LTN
scores ~0.2555 (near the 0.293 max) on all four single-study cohorts while
scoring 0.00052 on combined4, which pools those same four studies. Checked
directly against config: every GOLD single-study cell has `zero_inflated:
true` + `unconditional_sn: true` simultaneously — the gate's covariate
embedding has nothing to condition on and degenerates to an unconditional
random mask, the same "harmful without a covariate, 3x" regime the gate-ablation
table (`tab:gate`) already quantifies for `vatanen` (0.2507 gate ON vs 0.0829
gate OFF). Re-scored with the gate correctly off (ZOO `nogate` arm, prior-only
generation), single-study LTN lands at 0.09–0.18 (hmp_ibdmdb 0.090, vatanen
0.095, jiez 0.167, yachida 0.177) — most of the gap was a config bug, not a
property of single-study data. A smaller residual remains: gate-matched LTN
still degrades monotonically with batch count past a handful — combined4 (4
batches, gated) reaches 0.0007, while the 42–213-batch cohorts (also gated)
sit at 0.08–0.15. Read it as "LTN fidelity degrades with batch count, plus the
single-study cells had a gate bug," not two separate mysteries.

## The N=1000 roster (`--set n1000`)
`configs/treevae/sweep_n1000/` — every model × every cohort in `ALL_COHORTS`
(9 × 12 = **108 configs**), with every axis except the model and the cohort
pinned: `loss_mode="elbo"`, `uz_type="mhattn"` + `n_ctx=4`, **gates off
everywhere**, and `subsample: 1000`.

Why it exists: the GOLD matrix trains each cohort at its natural N (1.3k for
combined4 up to ~102k for hmc_qc), so reading it across cohorts confounds the
likelihood family with how much data it was fed. And GOLD's gate setting is
confounded with the likelihood — the DM family is gate-free by default while
LTN/LN default to `per_sample`. This roster removes both.

- **`subsample` caps the TRAINING set only.** Evaluation and scoring still build
  the full cohort, so these are 1,000-sample models read against the whole real
  distribution — a generalisation comparison, not a matched-N h². It is seeded
  off `cfg["seed"]`, so every cell of a cohort trains on the *identical* 1,000
  rows.
- **`ltn_paper` and `mbgan` are excluded.** Neither has a u→z conditioner at all
  (PaperLTN's mean model is linear in ψ-space; MB-GAN conditions its
  generator/critic directly), so neither can honour `mhattn` — including them
  would compare a different batch-effect mechanism against the other seven under
  one label. The roster is "every model that takes mh cross-attention": 7 × 12.
- Gate-off also puts the single-study cohorts in the configuration that fixes
  their known pathology (see `sec:single-study` above).

### The gated twin (`--set n1000_gate`, 84 configs)
`configs/treevae/sweep_n1000_gate/` is the same 84 cells with `zi_mode`
`batch_wide` instead of no gate, so the pair is a clean gate on/off ablation at
matched N. `batch_wide` is the deterministic (n_batches, K) "was taxon k ever
detected in batch b" table: after `p` is sampled, every taxon absent from the
target batch is zeroed and `p` renormalised (`model._apply_zi_mask`). It has no
parameters, takes no draw, and **never enters the likelihood** —
`_fixed_gate_logits` returns None for `batch_wide`, so `recon_pres` is 0 for
every model in the roster. It changes what is generated, not what was fitted.

`LTNCovVAE` admits this one gate on the same terms PaperLTN does, and still
refuses `per_sample` / `batch_binom` (a learned or stochastic gate would mask
the sec-2.4 question it exists to ask). `build()` was also fixed here: the
`ltn_mn` and `ltn_cov` branches used to force `zero_inflated=False`
unconditionally, which silently overrode an explicit `keep_gate` and would have
left three of the seven models ungated in a "gated" sweep. No pre-existing set
passes a `keep_gate` string with either family, so nothing already generated
changed.

**`batch_wide` saturates on few-batch cohorts and is near-useless there.** One
nonzero sample anywhere in a batch marks the taxon present, so on combined4
(4 batches, ~300 samples each) it masks **0.84%** of taxa — 146/149/147/149 of
149 marked present. Measured, combined4 at N=1000:

| model | gate OFF | `batch_wide` | Δ |
|---|---|---|---|
| DM | 0.000647 | 0.000811 | +0.000164 |
| DTM | 0.000771 | 0.000886 | +0.000115 |
| LTN-Cov(glasso) | 0.189999 | 0.190774 | +0.000775 |
| LTN-MN | 0.211583 | 0.211510 | −0.000073 |
| LN | 0.217214 | 0.222791 | +0.005577 |
| LTN-Cov(diag) | 0.230562 | 0.229865 | −0.000697 |
| LTN | 0.233690 | 0.237547 | +0.003857 |

Every Δ is well inside this cohort's own seed spread, so **combined4 is the
control, not the test** — read the gate axis on the many-batch cohorts, where a
single project observes only a slice of the taxa. The model ranking is the real
signal here: the conjugate DM family sits at ~0.0007–0.0009 while the entire
LTN family sits at 0.19–0.24, i.e. the gate-free LTN deficit documented above
is reproduced at matched N, and `batch_wide` does not rescue it.

**`cfg["subsample"]` used to be silently ignored by `train_treevae.py` and
`train_mbgan.py`** while `train_gibbs.py` / `train_cfm.py` / `train_ltn_pg.py`
all honoured it. Both now read it (CLI `--subsample` still overrides).

This is a behaviour change for **300 existing configs** that emit the key and
route to `train_treevae.py` — `zoo` (64), `unified` (96), `unified_healthy` (48),
`depth` (60), `age12` (32). Audited against the trained runs on disk (comparing
`z_latents.parquet` rows to the requested cap): **144 of 208 trained runs
carrying a cap trained on more data than their config asked for.** Severity is
entirely a function of how far the cohort exceeds the cap:

| cohort | cap requested | actually trained on | over |
|---|---|---|---|
| `hmc_denovo` | 20,000 | 145,773 | **7.3×** |
| `hmc_qc` | 20,000 | 101,736 | **5.1×** |
| `disease_nonnewborn` | 10,000 | 10,349 | 1.03× (negligible) |
| `healthy_nonnewborn` | 10,000 | 7,620 / 9,994 | under the cap — unaffected |

So the zoo's documented "N matched across rows, vae/paper capped, gibbs full"
contract never held: on the two HMC cohorts the vae/paper rows ran 5–7× over
their cap, at full N alongside gibbs. Re-running any of these sets now will
produce different cells, and existing checkpoints on `hmc_denovo` / `hmc_qc`
are not reproducible from their configs. Anything resting on a matched-N claim
for those two cohorts should be re-run before it is repeated.

## The section-3.3.1 sweep (Likelihoods) — added 2026-09-05
`experiments/gen_sec331_configs.py` writes `configs/treevae/sec331/{cmd,hmc}`,
**285 configs** (228 cmd + 57 hmc): six likelihood families plus the
Poisson-start ablation, x five cohorts (combined4, combined10,
disease_nonnewborn, healthy_nonnewborn, hmc_qc), scored on the three measures
thesis.tex sec 3.1.2 defines via `experiments/evaluate_paper_metrics.py`.

One factor at a time around a shared reference cell (`psi_cov="lowrank"` x
`uz_type="mhattn"`), so each axis reads against a common baseline and the array
has no internal dependencies:
- **A, output covariance** — diag | lowrank | full | glasso(lambda=1,10,100),
  for the four Gaussian-composition families. **PLN-Tree takes diag | lowrank |
  full only** — its covariance is a per-LEVEL transition kernel, which a
  graphical-lasso prior on one global precision matrix does not describe (that
  is why the count is 285 and not 290+; the three glasso arms x five cohorts
  are gone and ten ablation cells are new).
- **B, batch-effect decoder** — linear | film | mlp | xattn1 | mhattn |
  attention, for all six.
- **C, likelihood family** — LN (`flat`) | LTN (`tree`) | PLN (`pln`) |
  PLN-Tree (`pln_tree`) | DM (`dm_flat`) | DTM (`dm_tree`), plus one
  **Poisson-start ablation cell per cohort for LN and LTN** (`ln_pois` /
  `ltn_pois` = `poisson_depth: true`, at the reference covariance and
  conditioner). Read those against that cohort's own `ln`/`ltn` cell — the only
  difference is the log-total head — and against `pln`/`plntree`, which model N
  as part of the likelihood. Skipped on any cohort whose `count_depth` is a
  fixed integer, where every row carries the same N by construction.
  The covariance key is family-specific — `psi_cov` (tree), `logit_cov` (flat),
  `phi_cov` (PLN), `chain_cov` (PLN-Tree) — and the wrong one is SILENTLY
  IGNORED (or, on the PLN classes, taken only as a fallback alias), so the
  audit below rejects a config that names a key it does not run.
Pinned: `loss_mode="elbo"` (sec 3.3.2), `u_prior="standard"` (sec 3.3.3),
`zero_inflated=false`, `sample_mode="iid"`. DM/DTM run at `free_bits=0` with one
`free_bits=0.25` anchor cell per cohort.

**Four standalone sbatch files**, submitted from the repo root, are the
primary path:
```bash
cd ~/microbiome
sbatch experiments/sec331_preflight.sbatch   # 285 configs: build/train-1-step/audit
sbatch experiments/sec331_cmd.sbatch         # 228 tasks, 3h,  %16
sbatch experiments/sec331_hmc.sbatch         #  57 tasks, 6h,  %8
sbatch experiments/sec331_score.sbatch       #   8 shards, 5h  (after the two above)
```

**`experiments/py.sh` is how you run any of the PYTHON tools on DSI** — there
is no `python` on the login node's PATH, and the compute node images differ
from each other (`python3` has torch on some and not others). It carries
gold.sbatch's search order as a usable launcher:
```bash
./experiments/py.sh --which                                  # what it found
./experiments/py.sh experiments/sec331_scoreboard.py --promote
REQUIRE='torch, pandas, sklearn' ./experiments/py.sh <script>
```
Each is a thin wrapper: it carries only its own `#SBATCH` header (sbatch reads
those from the submitted file alone, so they cannot be shared) and then `exec`s
the existing `gold.sbatch` / `evaluate_paper_metrics.sbatch` engine with
`CFGDIR` / `RUNS_ROOT` exported. Nothing about repo discovery, the per-node
python search or the model routing is duplicated. Each also refuses to start if
the `--array` is NARROWER than its config set, which would otherwise silently
skip the tail (`gold.sbatch` already handles the wider case).

`./experiments/sec331_submit.sh` remains as a convenience that submits all
three and chains the scorer with `--dependency=afterany`.

**A duplicate config is a silent disaster, and file-sync clients create them.**
macOS left a `<name> 2.json` copy of all 290 configs here, carrying the
SUPERSEDED generation and the ORIGINAL `out_dir` — `gold.sbatch` globs `*.json`,
so the array would have run 579 tasks in which pairs trained different models
into the same directory, last writer wins, nothing in the logs. Both
`preflight_sec331.py` (filenames + `out_dir` collisions) and
`sec331_submit.sh` (filenames) now refuse to proceed.
**It happened again on 2026-09-08**: deleting the directory's `*.json` and
regenerating brought the sync client's own copies of the OLD files back within
minutes, so the check fired on a set that had just been regenerated clean.
`find configs/treevae/sec331 -name "* 2.json" -delete` clears them; re-check
right before submitting, not only right after generating.

**`experiments/preflight_sec331.py` does two jobs** and must be run before
submitting: it builds + trains one step + generates for every config, AND runs
`audit_identity`, which asserts each cell IS the likelihood its name claims —
the right decoder head and not another family's, `*_dist="legacy"`, the
requested covariance module actually built, eps genuinely moving the generated
composition (probed with a RANDOM eps), a covariate-free decoder (checked
STRUCTURALLY: `psi_cov_effect` is zero-initialised, so a numeric probe on a
fresh model cannot see it), and the gate off. Kept honest by four negative
controls — an LTN silently made a DTM, a gate left on, a mis-keyed covariance,
and a covariate-dependent decoder — all four of which it rejects.
It gained three checks on 2026-09-08: PLN-Tree must actually BE the chain
(every interior node emitted once, `[psi/2, -psi/2]` sibling coordinates, the
root log-rate reaching the first split, a backward-conditioned posterior); the
scalar log-total head must be present exactly when `poisson_depth` asks for it;
and a `chain_cov` that cannot be expressed is an error rather than a silent
no-op. That last one caught a real gap: the HMC stand-in bundle built a
CATERPILLAR tree, where every level has one split, so `chain_cov`
diag/lowrank/full all collapsed to the same module and three arms reported
IDENTICAL parameter counts. `synthetic_bundle` now builds a balanced tree
(~log2(K) deep, like a real phylogeny) and the three arms differ as they should. `experiments/sec331_scoreboard.py` ranks on `gen_bray_curtis`
(measure 2) with an explicit "tied within 10% -> take the simpler cell" rule and
`--promote`s one cell per (cohort, family) into the depth stage
(`gen_sec331_configs.py --stage depth`).

**`sync_from_dsi.sh` now takes `--root`** — it only ever pulled `outputs/gold`,
so a sweep writing anywhere else transferred nothing and reported "0 run dirs".
Use `./sync_from_dsi.sh --root outputs/sec331 --slim`.

### The metric set shrank to two numbers (2026-09-08)
`evaluate_paper_metrics.py` no longer computes **Shannon** or **Aitchison**.
What it reports is one distance and one alpha summary:
- `gen_bray_curtis` / `gt_bray_curtis` — Bray-Curtis, as the bias-corrected
  two-sample ENERGY statistic (not a mean pairwise distance), so an unbiased
  estimate may legitimately be negative.
- `gen_richness_rmse` / `gt_richness_rmse` — the ROOT of the squared richness
  error, in taxa. **The two are not comparable with each other**: the gt version
  squares a PER-SAMPLE error (y against its own M reconstructions), the gen
  version squares a difference of BATCH MEANS. Same units, different question.
  The `_sq` keys are still written, since the RMSE is a function of them.

Aitchison was dropped by explicit decision, not because it was wrong — note for
the record that it is the STRONGER of the two: Euclidean distance on CLR is a
proper metric of negative type, so its energy statistic is non-negative and zero
iff the distributions match, a guarantee Bray-Curtis (not even a metric — it
violates the triangle inequality) does not carry. Ranking on `gen_bray_curtis`
is therefore ranking on a statistic with no such guarantee.

**Every score JSON written before 2026-09-08 carries the removed keys**, so a
table must not mix vintages — rescore every run it draws on. `sec331_scoreboard.py`
and `sec331_thesis_tables.py` were updated in step; the two Aitchison and two
Shannon tables in thesis.tex (tab:sec331-gt-aitchison, -gt-shannon-sq,
-gen-aitchison, -gen-shannon-sq) no longer have a source and must be removed.

The scorer also now **resets both RNGs per run** and records
`eval_seed`/`m_draws`/`cap_per_batch`/`tail_temp`/`tail_cutoff` in the JSON —
the 2026-09-08 audit found a run's score depended on how many runs the same
process had already scored, so sharding a sweep differently changed the numbers.

### Covariance fidelity (`evaluate_cov_frobenius.py`, added 2026-10-16)
A separate scorer, not a fifth key in `metrics_paper.json` — it writes
`metrics_cov[_T<t>_c<c>].json` + `metrics_cov_per_batch*.csv` and touches no
existing score. Per batch, `F_b = ||off(S(Y_b) − S(Ytilde_b))||_F`: ddof=1
sample covariances of the PROPORTIONS over K taxa, with `off(A)` = A with its
diagonal zeroed, so only between-taxa covariances count. Then the SAME
equal-weight mean over the SAME batches (≥20 samples) as Bray-Curtis/richness:
`gen_cov_offdiag` against max(N_b, 200) prior draws, `gt_cov_offdiag` against
all M=30 posterior reconstructions of measure 1's ≤500 rows, pooled; `_rel`
divides by ||off(S(Y_b))||_F.
- **The measure is stamped.** Every JSON carries `cov_measure`
  (`"offdiag_frobenius_proportions"`, equal in the scorer and
  `table_metrics.COV_MEASURE`, pinned by the test). It changed on 2026-10-17
  from the FULL-matrix distance on proportions + CLR (`gen_cov_frob*`); a file
  without the current tag is rescored by the scorer (no `--overwrite` needed),
  counted missing by `--collect`, and ignored by the renderers, which also
  DELETE a twin `.tex` that has no current scores rather than leave
  old-measure numbers under the new definition.
- **Read `gen_cov_offdiag` against `gen_cov_offdiag_floor`, not 0.** A plug-in
  distance between finite samples is positive under identical distributions;
  the floor is that value for a perfect generator at this protocol's sizes,
  `sqrt((1/N_b+1/M_b)(mean_n sum_{j≠k} c_nj² c_nk² − ||off(S)||²_F))` with
  `c = y − ȳ`, from the real batch alone — one value per cohort, like `chance`.
  Tracks Monte Carlo to ~2% at N_b ≥ 60. On the historical `sec331` combined4
  DM/LTN cells it is 0.0096 against model values of 0.014–0.018. Posterior is
  paired with the real rows, so no floor.
- **Posterior draws are measure 1's draws**: same seeding, same numpy stream
  (it consumes measure 1's h² subsample draw too), so `gt_cov_*` and
  `gt_bray_curtis` come from identical reconstructions on one platform
  (`tests/test_cov_frobenius.py` [3], with a negative control). Prior draws
  are fresh under the same protocol — measure 2's cannot be replayed without
  refitting the posterior h² model, which consumes the torch stream between them.
- **What runs:** `experiments/thesis_runs.tsv`, 1,441 run dirs (54 bundles)
  tagged by table family — current `main/conditioner/hetero/rootdepth/raref/
  loss/amort/prior`, historical `hist_*`, and `temp_T<t>_c<c>` for the four tail
  arms. Built by patching each renderer's score reader to return its path, so
  regenerate it whenever a table's source changes. Not covered: the hand-entered
  historical temperature-control tables (laptop investigation, other transforms).
- **On DSI:** `./experiments/cov_frobenius_submit.sh [--dry-run]` — preflights
  checkpoints, then a 32-shard baseline + four 8-shard tail arrays, each with an
  afterany `COLLECT=1` job writing `outputs/_cov_frobenius/metrics_cov_all*.csv`.
  Shards are bundle-ordered and cost-balanced, so each loads a bundle once.
  Pull back: `./sync_from_dsi.sh --root outputs/_cov_frobenius --scores-only`.
- **Thesis twins.** Every Bray-Curtis/richness table has a covariance twin
  (`<name>_cov.tex`, label `<label>-cov`, 13 in all) rendered by the same table
  function: `experiments/table_metrics.py` separates what a table displays
  (`BC` | `COV`) from what it selects (always prior Bray-Curtis), so the twin
  shows the same model arms with prior/posterior off-diagonal scores and
  `floor` rows. The score readers attach a current-measure `metrics_cov*.json`
  (provenance must match the paper JSON), else the matching row of DSI's
  collect CSV — so pulling `outputs/_cov_frobenius` alone fills every table, and
  a stale local JSON never masks a current CSV row. CSV floats round-trip
  exactly (checked bit for bit on all 1,721 runs that had both). thesis.tex
  pulls each twin with `\InputIfFileExists`, so nothing shows until scores
  exist. The refactor leaves all 20 original table files byte-identical. Then
  rerun `render_current_ch3_tables.py` and `render_score_tables.py`.

### Kernel two-sample fidelity (`evaluate_mmd.py`, added 2026-10-18)
Unbiased Gaussian-kernel MMD² between real and generated compositions per
study, equal-weight mean over the same batches: the thesis's prior Bray-Curtis
energy statistic with −d replaced by `k = exp(−γ||x−x'||²)`. The kernel is
characteristic, so it sees the full joint distribution, dependence included;
unbiased, so a perfect model scores ~0 and there is NO floor row.
- **Same samples as the covariance scorer** (`ecf.posterior_draws` /
  `prior_draws`, factored out for this): posterior = measure 1's own
  reconstructions, all M per row pooled; prior = max(N_b, 200) draws. Each side
  subsampled to `--mmd-cap` 500 rows per batch for the O(n²) sums.
- **One γ per bundle and space**, 1/median squared distance among ≤2000 REAL
  compositions — never the generated ones, so every model on a cohort is scored
  in one RKHS. Stored as `gamma_clr` / `gamma_prop`.
- **Both spaces stored** (`gen/gt_mmd2_clr`, `gen/gt_mmd2_prop`); the thesis
  table shows CLR (`table_metrics.MMD`), switching is one line and no rerun.
- Stamped `mmd_measure = "rbf_mmd2_unbiased"` (same contract as `cov_measure`).
- **Tables (combined 2026-11-01):** `render_current_ch3_tables.py` now writes
  ONE table per comparison with all four measures (`table_metrics.ALL`):
  Bray-Curtis, richness RMSE, off-diagonal covariance (+ an `F_ref` reference
  row, named as thesis.tex's evaluation section names it) and MMD², under the
  original file name and label. Block tables stack four metric blocks;
  fit-cell tables (root count, rarefaction, loss, prior, amortization,
  temperature summary) stack four lines per cell, and `table_style` pins row
  labels to the first line. The render deletes any leftover `_cov`/`_mmd`
  twin next to a table it writes, and thesis.tex no longer inputs twins or
  has `app:mmd-tables`. Rendering with `BC`/`COV`/`MMD` still reproduces the
  older tables byte for byte. The history below describes that older layout.
- **Held-out intervals (2026-11-01):** `--holdout` sets `table_metrics.INTERVALS`
  (`--no-intervals` turns it off), so every score, including `F_ref` and the
  study/phenotype accuracies, prints as the seed mean with the half-width of a
  95% t-interval over seeds, `t_{0.975,n-1}·sd/√n` from the aggregate's
  `<key>_sd` (ddof=1) and `n_seeds`, in GUM concise notation:
  `0.0433(69)` = 0.0433 ± 0.0069, and a half-width ≥ 1 is written out,
  `41.16(8.47)`. Bold marks the lowest MEAN. The temperature summary's median
  over covariance cells is taken within each seed (from the per-seed
  `metrics_*_test*.json`), then averaged, because a median of seed means has no
  seed spread. The six five-cohort grids (covariance, batch map, root count,
  rarefaction, temperature summary and grid) show seed means WITHOUT their
  half-widths (`render_current_ch3_tables.WIDE_TABLES` sets the display-only
  `table_metrics.HIDE_INTERVALS`), so prior / posterior stay side by side on a
  portrait page (2026-11-07; with intervals they needed landscape pages, and
  stacking prior over posterior was tried and rejected). Hiding is display
  only: the temperature summary still takes per-seed medians. thesis.tex no longer
  inputs `sec331_holdout_seeds.tex` (still written), and its in-sample-only
  appendix tables (follow-up grids, historical temperature controls) sit
  inside `\ifholdout\else … \fi`.
- **Tables (split 2026-10-29, superseded):** every Bray-Curtis/richness table had TWO
  single-measure twins (`table_metrics.TWINS`): `<name>_cov.tex`
  (`table_metrics.COV`, off-diagonal covariance prior / posterior + floor rows,
  main text next to the original) and `<name>_mmd.tex` (`table_metrics.MMD`,
  MMD² prior / posterior, no floor), which thesis.tex collects in its own
  appendix section, `app:mmd-tables`. Until 2026-10-29 one `_cov.tex` twin
  carried both (covariance where Bray-Curtis is, MMD² where richness is); that
  form survives only as `table_metrics.COV_PAIRED`, for the in-sample
  follow-up grids in `render_score_tables.py`. `sec331_likelihood_mmd.tex` is
  now the likelihood table's MMD² twin, not the standalone table retired on
  2026-10-18.
- **Scope:** every manifest run (`--tags` default = all non-temperature tags)
  plus the four tail arms, like the covariance scorer; already-current scores
  are reused.
- **On DSI:** `./experiments/mmd_submit.sh [--dry-run]` — a thin wrapper that
  runs `cov_frobenius_submit.sh` with `PREFIX=mmd SCRIPT=experiments/evaluate_mmd.py`
  (same five arrays + collect jobs). Pull back
  `./sync_from_dsi.sh --root outputs/_mmd --scores-only`; `table_metrics.SOURCES`
  reads `outputs/_mmd/metrics_mmd_all*.csv` as the fallback.

### Tail-only temperature (`treevae.tail_temp`) — GENERATION ONLY
    w_k = p_k for p_k >= c;  c (p_k/c)^(1/T) for p_k < c;  then renormalise
Suppresses low-abundance probabilities while preserving the ratios among taxa
above `c`. It exists because LTN's richness deficit is excess low-abundance
SUPPORT, not a wrong dominant composition: at cMD's real depths
(`E[R|p,N] = sum_k {1-(1-p_k)^N}`, N up to ~5e8) a probability of 1e-9 is still
detected, which is how LTN generates ~146 taxa against a real 57 on combined4
while reconstructing dominant abundances well.

**It is deliberately NOT part of the likelihood.** `elbo()` never routes through
`_gated_props`, so the transform is applied at `generate` / `reconstruct` /
`reconstruct_predictive` and nowhere else. Three consequences, all pinned in
`tests/test_tail_temp_models.py` across all 8 families:
- **a temperature sweep needs NO retraining** — one checkpoint scores at every
  setting (`evaluate_paper_metrics.py --tail-temp/--tail-cutoff`, which writes
  to `metrics_paper_T<t>_c<c>.json` so an arm cannot overwrite the baseline);
- the state dict is unchanged, so any existing checkpoint can be loaded and
  scored at any temperature;
- `T=1.0` is the EXACT identity, not approximately.

Set via `model.set_tail_temperature(T, c)` — class attributes, not constructor
kwargs, because every concrete model here restates its own `__init__` in full
and threading a kwarg through eight of them would imply a structural setting
this is not. Measured on `combined4_ltn_lowrank_uzmhattn` at T=0.3/c=0.01:
`gen_richness_rmse` 93.9 -> 25.5 while `gen_bray_curtis` IMPROVED 0.1875 ->
0.1694, independently reproducing the 2026-09-08 investigation.

### Task 2: the root-count sweep (`configs/treevae/sec331_rootdepth`)
A SEPARATE sweep from the PLN re-sweep, and it covers the four families that
CONDITION on N: `ltn`, `ln`, `dtm`, `dm`. 140 configs = 4 families x 7 arms x 5
cohorts, all at the pinned cell (`uz_type=mhattn`; `glasso_lambda=1` through
`psi_cov`/`logit_cov` for LTN/LN — DTM and DM are conjugate and carry no
covariance parameter at all, so they run at their family default).

| arm | `count_depth` | `depth_gen` | `poisson_depth` |
|---|---|---|---|
| `Nfixed1k/10k/100k/1m` | 1e3 / 1e4 / 1e5 / 1e6 | empirical | — |
| `Nreal` | the cohort's own (`n_reads` / `observed`) | empirical | — |
| `Npoisrate` | real | **poisson** | — |
| `Npoisroot` | real | empirical | **true** |

**The two Poisson arms are different models, which is why both are kept.**
- `Npoisrate` (`depth_gen="poisson"`): `N ~ Poisson(lambda_b)`, ONE free rate per
  batch estimated from the objective. Independent of the sample's latent state,
  so it models STUDY-level depth.
- `Npoisroot` (`poisson_depth=True`): `N | phi0 ~ Poisson(exp(phi0))`,
  `phi0 ~ N(mu0(z), sigma0^2)`. Per-sample, z-conditioned, and Poisson-LOGNORMAL
  so it carries real depth over-dispersion. This is PLN-Tree's root transplanted
  onto these likelihoods WITHOUT its level-wise chain — the composition model is
  untouched.

**`poisson_depth` was silently ignored on DTM/DM until 2026-09-08.**
`TreeDMVAE`/`FlatDMVAE.__init__` accepted the kwarg and their `elbo` already
called `depth_loss` (which dispatches on `self.total`) — but
`loader.model_extras` never FORWARDED it for `dm_tree`/`dm_flat`, so a config
setting it trained a plain DM under a name claiming a Poisson root, with nothing
raised. Fixed; `tests/test_poisson_root.py` now asserts, for all four families,
that the head is built, adds parameters, moves the loss, and generates.

**`preflight_sec331.py`'s identity audit rejected the same combination on a
false premise** — "dm_flat models N as part of its likelihood already". It does
not: DM is `p ~ Dir(alpha), x ~ Mult(N, p)` and DTM is Beta-Binomial splits from
a SUPPLIED root total, both conditioning on N exactly as LN/LTN do. That was a
scope restriction inherited from `poisson_depth`'s LN/LTN-only plumbing, not a
property of the likelihood. The guard now rejects the real contradiction instead:
`poisson_depth` on `pln`/`pln_tree`, which derive N themselves and would end up
with two competing depth models.

**PLN/PLN-Tree are NOT in this sweep.** They model N by construction, so
`depth_gen="poisson"` is refused as a second depth model and a FIXED
`count_depth` is refused as a degenerate target (see the PLN re-sweep section).
Their Poisson root is not an arm; it is the default, and their real-depth cell is
the main-matrix cell. Their depth axis is rarefaction instead — next section.

### The rarefaction stage (`--stage rarefy`, added 2026-09-23)
The depth axis the PLN class CAN take, and the answer to "was root count only
tested on LN/LTN?" — yes: the 140 root-count cells are DM/DTM/LN/LTN only.
`tree.rarefy_depth(depth_n, frac, floor=10)` scales each row's OWN depth, so the
depth distribution moves down while keeping its SHAPE. Measured on combined4,
`rarefy_frac` 1.0 / 0.1 / 0.01 / 0.001: median 42.9M → 4.29M → 429k → 42.9k with
**CV pinned at 0.408 at every rung**. That is the whole point — N stays an
over-dispersed random variable for the Poisson root to explain, where a fixed
`count_depth` makes it a point mass.

- Config key `rarefy_frac` (default 1.0 = exact identity) + `min_rarefied_depth`
  (default 10, a floor so a shallow row cannot rarefy to an empty composition;
  it breaks CV-preservation for the rows it touches and says how many).
- Implemented in BOTH loaders on their real-depth paths only — `data.py`
  (`count_depth="n_reads"`) and `hmc.py` (`"observed"`, where it resamples the
  row's composition at the reduced depth rather than scaling the observed
  integers). `cell()` raises if `rarefy_frac<1` is paired with a fixed depth.
- **`rarefy_frac`/`min_rarefied_depth` are in `BUNDLE_KEYS`**, so a rarefied
  bundle cannot be served from a full-depth cache entry — the exact bug class
  that bit `preflight_sec331.py`'s cohort-only key.
- Sweep: `gen_sec331_configs.py --stage rarefy` → 40 configs (2 families × 4
  rungs × 5 cohorts) at the pinned cell, run by
  `experiments/sec331_raref_{cmd,hmc}.sbatch` and scored by
  `sec331_raref_score.sbatch` (`RUNS_ROOT=outputs/sec331_raref`). `--families`
  adds the four conditioning families (+60 cells), which is what would make the
  rarefaction axis comparable across all six.
- **The rungs are RELATIVE**, so one fraction is a different absolute N per
  cohort (cMD median ~30M vs HMC ~36k). And as in the fixed-depth grid, each arm
  is scored against its OWN rarefied reference, so this measures sensitivity to
  depth construction, not fidelity to the original high-depth data.
- `preflight_sec331.py` cannot see this axis: its bundles are shape-matched
  SYNTHETIC data, so the four rungs of a cell report near-identical losses there.
  That is expected, not a no-op — the real check is the bundle-level depth/CV
  table above and `tests/test_rarefaction.py`.

### The cMD root-count re-run on RCC (`gen_cmd_depth_rerun.py`, added 2026-11-05)
Every current-table cMD run (404: main, conditioner, hetero, loss, prior, amort;
all were fixed `count_depth=100000`) x four depth arms x seeds 0-4, held out
70/30 like `holdout`: **8,080 configs** in `configs/treevae/depth_rerun/cmd/`,
runs under `outputs/depth_rerun/<arm>/s<seed>/...`, manifest
`experiments/depth_rerun_runs.tsv` (its `source_run_dir` is a per-ARM key so
the four arms of one source run aggregate separately).
- `nreads` — `count_depth="n_reads"`, real depth, empirical bootstrap.
- `nreads1k` — `rarefy_frac=0.001` with a **smooth floor**:
  `N' = min(R, ((R/1000)^4 + 10000^4)^(1/4))` (`rarefy_soft_floor`,
  `rarefy_soft_power`, in `tree.rarefy_depth` and `BUNDLE_KEYS`). A plain /1000
  sends the shallowest rows (323k reads) to ~323 counts; measured on the four
  cohorts a row keeps 63-68% of its observed taxa at N=1,000, 88-90% at
  10,000, 96% at the median /1000 depth. The floor lifts the 0.3-4% of rows
  under 10k by >=19%, moves 3-8% of rows by >5% and 16-33% by >1% (the 10-22k
  band), and the median row by 0.07-0.34%. Pinned in
  `tests/test_rarefaction.py` [4b].
- `pois_global` / `pois_batch` — `nreads1k`'s data, `depth_gen="poisson_global"`
  / `"poisson"`. Only generation differs from `nreads1k`.
Submitted on Midway3 by `experiments/depth_rerun_submit.sh
preflight|train|score|status` (`ACCOUNT=` required, `PARTITION` default
`caslake`), a chunked feeder over `depth_rerun_train.sbatch` (a gold.sbatch
wrapper) and `holdout_score.sbatch`, whose `OUTDIR`/`MEAN_ROOT`/`AGG_DIR` are
now env-overridable (defaults unchanged).

### Submitting the 2026-09-08 re-sweep: `experiments/sec331_pln_submit.sh`
Four sweeps, only two of which are training. Run it from the repo root on the
DSI login node after `./sync_to_dsi.sh`; `--dry-run` prints the sbatch lines.

| | what | runs | depends on |
|---|---|---|---|
| A | RESCORE `outputs/sec331` at baseline | 290 | nothing |
| B | TRAIN the PLN re-sweep (task 1) | 95 | nothing |
| B2 | TRAIN the root-count sweep (task 2) | 140 | nothing |
| C | SCORE `outputs/sec331_pln` and `outputs/sec331_rootdepth` | 235 | B / B2 |
| D | TEMPERATURE arms, 4 settings x both roots | 8 arrays | B (pln half) |

**A is mandatory, not optional.** The metric set changed, so every
`metrics_paper.json` already on disk is a now-unproducible schema and any table
mixing a pre- and post-change score is wrong. It costs no GPU — inference over
checkpoints that already exist.

**D costs no GPU either**: the tail temperature is a generation-time transform
the likelihood never sees, so the same checkpoints are simply re-scored. Grid is
T in {0.3, 0.5} x c in {0.001, 0.01}, the settings the 2026-09-08 calibration
selected per cohort. Arms default to `--name-filter uzmhattn` (140 of the 290
runs) — the "across mhattn decoder" the sweep was specified at; `TEMP_FILTER=`
scores every cell instead.

**Each arm writes its own files**, so nothing overwrites anything:
`metrics_paper_T<t>_c<c>.json` per run and
`_paper_metrics_scoreboard_T<t>_c<c>_shard<i>of<n>.csv` per shard. The CSV tag
was ADDED for this — without it the concurrent arms all wrote
`_paper_metrics_scoreboard_shard<i>of<n>.csv` and the last writer silently won.
T=1 keeps the historical names.

The script passes `RUNS_ROOT`/`EXTRA`/`CFGDIR` through the ENVIRONMENT rather
than `--export=ALL,VAR=...`, because `EXTRA` now carries spaces
(`--overwrite --tail-temp 0.3 ...`) and SLURM's `--export` parses its own
comma/equals list. `sync_from_dsi.sh --root` must be run for BOTH roots.

### The PLN re-sweep (`configs/treevae/sec331_pln`, `sec331_plndepth`)
`src/treevae/pln.py` was rewritten on 2026-09-08 to the paper-faithful `PLNVAE`
(joint Gaussian taxon log-rates) and `PLNTreeVAE` (level-wise Gaussian Markov
chain, Poisson root); the old Poisson-root LN/LTN aliases live on as
`poisson_depth=True` (`ltn_pois`/`ln_pois`). **Every trained `pln`/`plntree`
cell in `outputs/sec331` is therefore a different model from what its config
now names** — 110 run dirs, and the source of the PLN rows in thesis.tex
tables 1-11.

95 configs re-emit the two families (full axes A+B, 5 cohorts). They are written
to their own config root AND their own `--run-root outputs/sec331_pln`, because
the config NAMES are unchanged and the default root would have silently
overwritten those 110 run dirs in place.

**There is no PLN depth stage, and there must not be one.** A `--stage plndepth`
briefly existed and was removed on 2026-09-08 once its 50 cells were examined:
10 were exact duplicates of main-matrix cells (differing only in `depth_gen`
written explicitly rather than defaulted to the same value), and the other 40
were structurally uninformative. A fixed `count_depth` resamples EVERY row to
the same N -- measured, row-sum sd is exactly 0 with one unique value -- and
pln/pln_tree MODEL N. Fitting a Poisson to a point mass is impossible by
construction: even at the optimum `lambda = n` the NLL is
`~0.5*log(2*pi*n)` nats/row, which grows **+1.15 nats per 10x depth**. A fixed
ladder for these families would therefore have produced a clean monotone
"PLN fits worse at higher depth" trend that is an artifact of how the arm was
built. `cell()` now RAISES on a fixed `count_depth` for pln/pln_tree, so no
stage can reintroduce it. The real-depth cell already lives in the main matrix.
A genuine depth experiment for these families would need PER-ROW rarefaction
(preserving depth variation), which is not implemented.

**There is no "Poisson vs fixed root" axis for PLN.** PLN and PLN-Tree model N
as a Poisson on the root log-rate BY CONSTRUCTION, and the constructor refuses
`depth_gen="poisson"` outright as a second, redundant depth model. The root-count
axis for these families is what N the DATA carries — fixed 1k/10k/100k/1M vs
real per-sample — and the "Poisson root at real depth" cell IS the `Nreal` arm.
`depth_gen="poisson"` stays meaningful for `ltn_pois`/`ln_pois`, where N is
genuinely optional.

PLN-Tree takes `chain_cov="diag"` at the pinned cell, not glasso: `chain_cov`
names a per-LEVEL transition kernel, which has no glasso form (`NO_GLASSO`).

**`preflight_sec331.py`'s bundle cache was keyed on cohort alone**, but
`count_depth` SHAPES the bundle (`batch_depth_pool` only exists on the
`n_reads` path). Every config in the original 290-cell sweep shared a cohort's
`count_depth`, so this stayed latent; the root-count stages are the first to
vary it within a cohort, and the alphabetically-first fixed-depth config
poisoned the cache so every `n_reads` config after it failed. Now keyed on
(cohort, count_depth). The pre-existing `--stage depth` had the same bug.

### `psi_dist`/`logit_dist` defaulted to "dirichlet", which made `tree`/`flat` NOT LN/LTN — REVERTED 2026-09-05
Measured 2026-09-05. For a config silent about these keys,
`loader.model_extras` gives `tree` `psi_dist="dirichlet"` and `flat`
`logit_dist="dirichlet"`, with `psi_eps_to_mlp`/`logit_eps_to_mlp` False. Then:
- `tree` scores counts with `betabinom_tree_loglik` — the SAME function
  `dm_tree`/DTM uses. It is a Dirichlet-tree multinomial, not a
  logistic-tree-normal. `flat` likewise becomes a Dirichlet-multinomial.
- the psi/logit residual eps is drawn and charged a KL, but its realized value
  never reaches the decoder (`_psi_cond` returns `h_dec` alone), so **`psi_cov`
  / `logit_cov` — diag, lowrank, full, glasso, every `glasso_lambda` — cannot
  move the generative distribution.** Verified directly: with a silent config,
  `max|props(eps=0) - props(eps=5)|` is exactly `0.0` for both families.
**The defaults are now reverted, so LTN is `TreeRatioVAE` and LN is `FlatVAE`
again.** `psi_dist` and `logit_dist` both default to `"legacy"`:
`psi/logits = mu(z) + eps`, `eps ~ N(0, Sigma)` — the model thesis.tex sec 2.2
defines, stochastic given z (eps is a genuine drawn latent, NOT a point
decoder), with Sigma the thing `psi_cov`/`logit_cov` names. `FlatVAE` gained the
`logit_dist="legacy"` arm it never had, so the flat family finally reaches the
same four covariance shapes on one class; `FlatVAE(logit_cov=m, legacy)` is
parameter-identical to `LNCovVAE(m)`, pinned in `tests/test_likelihoods.py`
(moved there from `test_pln.py` on 2026-09-08, next to the tree side's
`TreeRatioVAE`/`LTNCovVAE` equivalence it mirrors).

`logit_explicit_effects` stays True: a POINT decoder is not an LN either, which
is what the 2026-09-02 change correctly fixed — only the output DISTRIBUTION is
reverted, not the stochasticity.

**Old checkpoints still reload exactly.** `_psi_flags_from_state_dict` reads the
flags off the saved weights whenever the config is silent, and now resolves
`"legacy"` explicitly on the flat side too (`logit_residual.*` present but
neither `dec_alpha` nor `logit_out_cov`) rather than falling through to whatever
the default currently is — that default has moved twice.

**The inert combination now warns.** `model._warn_inert_eps` fires a
`RuntimeWarning` whenever `*_dist` is `gaussian`/`dirichlet` with
`*_eps_to_mlp=False` and an explicit residual. A warning, not an error:
checkpoints trained between 2026-09-02 and 2026-09-05 are in exactly this state
and must stay loadable.

**Softmax shift-invariance is the flat family's null direction.** Probing "is
eps live?" on `flat`/`pln` with a CONSTANT eps returns exactly 0 —
`softmax(x + c1) = softmax(x)` — and proves nothing. Probe with a random eps.
The tree family has no such null direction (psi are node log-odds).

## Held-out evaluation (`holdout`, added 2026-10-22)
Every score the thesis tables showed through 2026-10-21 was IN-SAMPLE: training
used an 85/15 train/val split for early stopping, and every scorer then read
the full cohort, training rows included. The held-out protocol fixes that.

- **`cfg["holdout"] = {"test_frac": 0.3, "seed": s}`** (`src/treevae/holdout.py`)
  holds out round(0.3·N_b) rows of EVERY study. Stratifying by study is
  required: the u→z conditioner learns per-study context tokens (an unseen
  study cannot be generated), and every measure is an equal-weight mean over
  studies. The early-stopping val split (`val_frac`) is carved from the 70%, so
  the fit sees ~60%. Within a study rows are ordered by sample id before a
  per-study seeded permutation, so the split is independent of bundle row order
  and of which other studies exist.
- **Why 70/30 and not 80/20:** every cohort's study floor is 50 samples, so 30%
  leaves ≥15 test rows in every study, and the holdout scorers use
  `--min-batch-n 15`, so ALL studies are scored. At 80/20 the smallest studies
  keep 10 rows, and at the old 20-row cutoff 17/45 disease, 15/36 healthy and
  105/322 HMC studies drop out of the "equal-batch" mean.
- **`cfg["train_seed"]`** seeds model init, val split and minibatches.
  `cfg["seed"]` still seeds the DATA (multinomial count resampling, a
  `BUNDLE_KEYS` entry), so the five replicates of a cell share one bundle.
  Without `train_seed` a run keeps the legacy RNG path, bit-identical.
- **Train-only construction.** `train_treevae.py` builds the model from
  `holdout.training_bundle(...)`: the training rows, with `batch_taxon_present/
  prev` and the real-depth pool recomputed from them (`row_depths` inverts the
  pool exactly), so VampPrior pseudo-inputs, gate tables and generated depths
  never see a test row. The taxon filter and pruned tree are NOT refit per
  seed: unsupervised feature-space definition, and refitting would give every
  seed a different K. `holdout` + `ood_filter` is refused; `train_mbgan.py`
  refuses `holdout` outright.
- **Scoring is test-only, structurally.** The checkpoint stores the test
  indices + a sha1 of their sample ids (`ckpt["holdout"]`, also
  `holdout_split.json`). `holdout.eval_view` re-derives the split, refuses on
  any drift (`HoldoutMismatch`), and rebuilds the model from the training
  bundle. All three scorers (`evaluate_paper_metrics/cov_frobenius/mmd.py`)
  then read only test rows — measure-1 targets, measure-2/covariance reference
  samples and floor, measure-3 probe rows, the MMD bandwidth — and write
  `metrics_{paper,cov,mmd}_test[_T<t>_c<c>].json` stamped `eval_split="test"`.
  There is no flag that scores a holdout run in-sample; `--require-holdout`
  additionally refuses runs without a split. Checkpoints without one score
  exactly as before (verified: all 30 in-sample tables re-render byte-identical).
- **The sweep:** `gen_holdout_configs.py` replicates every current-table run in
  `thesis_runs.tsv` (850; hist_* excluded) × seeds 0–4 = **4,250 configs** in
  `configs/treevae/holdout/{cmd,hmc}/s<seed>__<root>__<name>.json` (seed-major),
  out_dirs under `outputs/holdout/s<seed>/<root>/<cohort>/<name>` — no existing
  run can be overwritten. Manifest: `experiments/holdout_runs.tsv`.
- **On DSI:** `./experiments/holdout_submit.sh preflight` (two 2-epoch jobs,
  logs must end `PREFLIGHT OK`), then `nohup ./experiments/holdout_submit.sh
  train &` (one feeder, chunks of 40 HMC / 50 cMD, at most two chunks per
  loader in flight, so <= 8 HMC + 16 cMD tasks run at once; queue <= 190), then `holdout_submit.sh
  score` (64 + 4×16 shards, afterany aggregate). Both stages skip finished
  work, but `train` must not be rerun while hold* tasks are pending (a cell is
  skipped only once best_model.pt exists, so pending cells would be queued
  twice into one out_dir); the script refuses unless FORCE=1.
  `ONLY=cmd|hmc` restricts a `train` pass (and its refusal check) to one
  loader, so one pass per loader can run side by side, and
  `TIME_CMD`/`TIME_HMC` override the walltime (a last pass over timeouts).
  `score` can run before training is complete: the scorers skip runs with no
  best_model.pt ("not trained yet", not FAILED), so a rerun scores just those.
  `./experiments/py.sh experiments/holdout_status.py` (read-only) reports every
  cell as trained/running/failed/timeout/oom/died/not started from the task
  logs + squeue, flags trained runs with no or mismatched split, NaN loss,
  best epoch <= 2, or best val loss outside 0.67-1.5x the source run's, and
  `--list failed,timeout,oom,died` / `--list suspect` names them.
- **Two DSI limits hit on 2026-10-24.** (1) SLURM rejects array indices at or
  above MaxArraySize ("Invalid job array specification" at 1000-1049), so the
  feeder now writes the still-untrained configs to
  `configs/treevae/holdout/_todo/<loader>_<stamp>.txt` and submits chunks as
  `--array=0-49` with `CFGLIST=<that file>` + `IDX_OFFSET` (both new, optional
  `gold.sbatch` env vars; unset = the historical glob/index behaviour). (2) The
  home QUOTA filled, killing tasks and the sync. Holdout runs therefore write
  LEAN outputs (`lean_outputs`, default on for holdout): only best_model.pt,
  holdout_split.json and training_history.csv (3 files, not 7; ~70% fewer
  bytes), and every run now writes best_model.pt LAST via temp file + rename,
  so its existence (gold.sbatch's skip test) always means a complete run.
  `holdout_status.py` flags `corrupt_ckpt` (empty, or unloadable with --deep).
  `sync_*_dsi.sh` share `dsi_common.sh`: one ssh connection, keepalives, retry
  on a dropped link, and an immediate stop on "Disk quota exceeded".
  Compute: the source runs' logs put training at roughly 200 task-hours per
  seed (HMC ~70% of it), so ~1,000 task-hours for five seeds before the ~30%
  smaller fit.
- **Aggregation + tables:** `holdout_aggregate.py` averages each cell's seeds
  into `outputs/holdout/_mean/<root>/<cohort>/<name>/metrics_*.json` (+`_sd`,
  `n_seeds`), only when all seeds are scored (`--min-seeds` to preview);
  `render_current_ch3_tables.py --holdout` renders the same tables from that
  mirror into `thesis_assets/holdout/` plus `sec331_holdout_seeds.tex`.
  `holdout_consistency.py` (read-only, `[--tail _T<t>_c<c>]`) asks whether
  the seeds agree: per-metric ICC (share of variance due to the arm, not the
  seed), whether each table's prior-Bray-Curtis winner wins seed by seed
  (Kendall's W; "close calls" = runner-up within a paired-over-seeds t), and
  whether it matches the in-sample winner. It reads the per-seed test JSONs
  directly, so it runs on partial sweeps, before aggregation.
  thesis.tex's `\holdouttrue` switches every current table input
  (`\resultsdir`) and the protocol paragraph in sec:evaluation together.

## The PLN family (`pln`, `pln_tree`; `src/treevae/pln.py`) — REWRITTEN 2026-09-08
The one active family that models ABSOLUTE counts: N = sum_k X_k is a
consequence of the model, never an input to it. Both members are now the models
their papers define, not compatibility aliases.

**`pln` — multivariate Poisson log-normal** (`PLNVAE`, thesis.tex sec 2.2.3):

    phi_n = mu_phi(z_n) + eps_n,  eps_n ~ N(0, Sigma)
    X_nk | phi_n ~ Poisson(exp(phi_nk))          independently over the K taxa

The K taxon log-rates are JOINTLY GAUSSIAN given z — the assumption the model
is named for. `Sigma` is `phi_cov` and takes the whole existing covariance
family (diag/lowrank/full/glasso via `make_psi_residual`), so the sec-3.3.1
covariance axis applies to it unchanged; `logit_cov` is accepted as an alias.
The encoder feature is `log1p(counts)`, not CLR — CLR divides the total out and
this model has to explain it.

**`pln_tree` — PLN-Tree** (`PLNTreeVAE`, Chaussard/Bonnet/Gassiat/Le Corff,
[arXiv 2406.17361](https://arxiv.org/abs/2406.17361)): a latent Gaussian Markov
chain down the LEVELS of the phylogeny, with a Poisson root.

    Z^1 ~ N(mu_1(z), sigma_1^2)                     the root log-rate
    X^1 | Z^1 ~ Poisson(exp(Z^1))                   == the total N
    Z^{l+1} | Z^l ~ N(mu_theta(Z^l, z), Sigma_theta(Z^l, z))
    split at node k: Binomial(X_k^l, sigmoid(psi_k)), psi_k = Z_left − Z_right

On a binary tree the paper's multinomial split IS the binomial split LTN
already implements, so the observation model is `ltn_log_likelihood` on the
assembled psi plus one Poisson term at the root — and the difference from LTN
is exactly the paper's contribution: psi comes from a level-wise Markov chain
whose first layer is the absolute total, instead of one joint Gaussian over all
nodes with N conditioned on. `tree.tree_levels` derives the level structure
from the two masks (the real cMD phylogeny: 22 levels, ≤32 nodes per level, 21
transitions). Details:

- **the paper's identifiability projection is BUILT IN.** Each split emits one
  log-odds and the children carry `[psi/2, -psi/2]`, which is `P^l = I −
  11^T/|C_k|` for a binary sibling group, so the chain is parameterised
  directly in the identifiable coordinates rather than projected afterwards.
- **inference is the paper's residual amortized BACKWARD posterior**: a forward
  GRU over per-level observation embeddings gives `E^l`, then Gaussian factors
  `q(Z^l | Z^{l+1}, E^l, X^l)` are sampled from the deepest layer up.
- **`chain_cov`** (`diag` default | `lowrank` | `full`) is the per-transition
  covariance, via `torch.distributions`. `glasso` is REFUSED, loudly: its L1 is
  a prior on one global precision matrix, which is not what a transition kernel
  decoded from the previous layer is. `psi_cov` is accepted as an alias.
- **the chain's latent term is a single-sample estimate** `log q(Z|X) − log
  p(Z|z)`, not a layer-wise analytic KL: the forward prior and the backward
  posterior factorise in opposite orders, so there is no matching pair of
  Gaussians to hand to `kl_divergence`. The paper's closed-form first-layer
  M-step updates are likewise not used — everything trains by SGD jointly with
  the encoder, like every other model here.
- **the posterior also reads the encoder hidden state `h`.** The paper has no
  latent above the chain; here `p(Z|z)`'s mean is conditioned on the batch
  through z, so q would be needlessly loose without it. q stays a function of
  the DATA (h is q(u|x,s)'s own hidden state, not of the sampled z), so the
  bound stays valid — the same amortization `TreeRatioVAE` uses for its psi
  residual.

Both members are **gate-free by construction** (the constructor refuses
`zero_inflated=true`): the Poisson generates its own zeros, so a gate
double-suppresses exactly as it does for DM/DTM. Both refuse
`depth_gen="poisson"` too — they already model N. Generation draws the
composition and N from ONE latent draw (`_gated_props` stashes the N it drew
and `_resolve_depth` consumes it); reconstruction reuses the input row's own
observed N, as every other family does.

### "LN/LTN with a Poisson start" is now `poisson_depth`, an ABLATION
What `pln`/`pln_tree` meant before 2026-09-08 was LN/LTN plus a SCALAR
log-normal Poisson head for the total:

    phi_0 | z ~ N(mu_0(z), sigma_0^2),   N | phi_0 ~ Poisson(exp(phi_0))

with the composition model untouched. That is not PLN — `phi_0` is a free
scalar latent rather than `log sum_k exp(phi_k)` of the same jointly Gaussian
K-vector, so the taxon log-rates are not jointly Gaussian — but it IS the clean
one-factor "is N modelled or conditioned on?" contrast, so it survives as
**`poisson_depth: true` on `TreeRatioVAE`/`FlatVAE`** (`model._init_common`;
`PoissonTotal` and the Poisson log-pmf moved to `src/treevae/depth.py`). It adds
`total.*` and nothing else to the state dict, and the loss is the sibling's loss
plus the depth NLL — both pinned in `tests/test_pln.py` [5]. Off by default, so
every existing checkpoint is bit-identical.

`depth_loss` still dispatches on the presence of `self.total`, so its scalar
variational machinery is unchanged: the analytic Gaussian ELBO with a
differentiable one-dimensional solve for `q(phi_0 | N,z)`'s mean and variance,
with `depth_recon`/`depth_kl`/`depth_sigma` in the training history. Because the
rate is log-NORMAL, `E[N] = exp(mu_0 + sigma_0^2/2)`, not `exp(mu_0)`.

**Old checkpoints still load.** `loader._legacy_poisson_root` reads the WEIGHTS
(not a date or a config flag): a `pln`/`pln_tree` checkpoint carrying the LN/LTN
output head plus `total.*`, and no `dec_phi`/`trans`, is rebuilt as
`flat`/`tree` + `poisson_depth=True` — as the ablation it actually is. Every
`outputs/sec331` run trained before 2026-09-08 under those two names is one of
these; **their scores are the ablation's, not the published models'**, and the
sec331 cells have to be re-run to say anything about PLN or PLN-Tree.

## Depth: `count_depth="observed"` was rejected, and `depth_gen` (2026-09-05)
- **`count_depth="observed"` crashed every HMC config.** Verified fixed
  end-to-end afterwards: an `hmc_qc` cell now loads, reports `depth=observed
  (real per-sample counts)`, trains and reloads. `hmc.build_hmc_dataset`
  accepts it (it means "use the real per-sample read counts"), but
  `_CovVAEBase._init_common` raised `count_depth must be an int or the sentinel
  'n_reads'`. All 554 HMC configs in the catalog set it, including `hmc_qc` —
  the cohort thesis.tex sec 3.2.2 describes — so none of them could train. The
  hmc_qc runs on disk were trained from a DIFFERENT config (`count_depth:
  100000`, `min_study_samples: 100`). Fixed: `model.REAL_DEPTH_MODES =
  ("n_reads", "observed")`, both meaning "the row's own real depth", accepted by
  every model constructor and by `MBGAN`.
- **`depth_gen`** (`"empirical"` default | `"poisson"` | `"poisson_global"`) is
  the generative model of N, orthogonal to `count_depth` (which fixes what N is
  in the DATA). `"poisson_global"` (added 2026-11-05) is the per-batch law with
  ONE shared rate (`depth_log_lambda` has one entry; `model.depth_rate_index`);
  PLN/PLN-Tree take it at generation as the global mean real depth
  (`pln.PLN_DEPTH_LAWS`). Pinned in `tests/test_depth_model.py` [4].
  `"empirical"` bootstraps N from the target batch's real depths — unchanged
  behaviour, no parameter, no loss term. `"poisson"` fits `N ~ Poisson(lambda_b)`
  with a per-batch rate estimated from the objective (`model.depth_loss`),
  initialised at the GLOBAL mean depth so the per-batch estimate is real.
  Requires a real-depth `count_depth`. The depth term is rescaled by
  `1/depth_ref`: lambda appears in no other term so a positive constant cannot
  move `lambda_hat`, but it keeps `d/dlog_lambda = (lambda - N)/ref` at O(1)
  instead of O(1e7) — which matters because `train_treevae` clips the GLOBAL
  gradient norm to 5.0. The UNSCALED nll is reported as `depth_nll`.
  Verified in `tests/test_depth_model.py`: lambda_hat matches the closed-form
  MLE to 2e-6 under that clip.

## The latent prior `u_prior`, and the Dirichlet latent (added 2026-09-23)
`u_prior` selects what `p(u)` generation draws from: `"standard"` (N(0,I),
default) | `"learned_gaussian"` | `"learned_mog"` (+`u_prior_components`) |
`"vamp"` (a class wrapper, not a constructor arg) — all four keep `u` in R^L
with a Gaussian `q` — plus **two arms that replace the LATENT ITSELF**:
- `"dirichlet"` — `q(u|x,s) = Dir(alpha(x,s))`, `p(u) = Dir(1,…,1)`: uniform on
  the simplex, the isotropic analogue of N(0,I), no free prior parameters.
- `"learned_dirichlet"` — the same with `alpha_0` fitted (stored as
  `log_alpha0`, so it starts at Dir(1,…,1) and stays positive).

`model.DirichletLatent` owns its own encoder head; the Gaussian `enc_mu`/
`enc_logvar` heads are unused on this path. The KL is the analytic
Dirichlet–Dirichlet one (`torch.distributions.kl_divergence`) and the draw is
`Dirichlet.rsample` (implicit reparameterisation, so gradients reach alpha).

**How it reaches all six families without touching one `elbo()`:** every family
already does `_posterior(h)` → `_reparam_q(mu, logvar, factor)` →
`_u_prior_kl(mu, logvar, u, factor)`. Under a Dirichlet latent `_posterior`
returns **alpha in the `factor` slot** and those two hooks dispatch on
`self.u_dirichlet`, so the substitution is stateless — no tensor cached between
calls — and no family code changed. `_reparam_q`/`_u_prior_kl` RAISE if the
factor is missing rather than falling back to a Gaussian draw.
- `encode()` returns the **Dirichlet's own** mean and log-variance, so the
  study/phenotype probes, latent plots and dashboard read the right moments.
- **`_posterior_mean(h)`** is new and is what every point-reconstruction path
  now calls (`reconstruct` in model/ltn_cov/pln, 7 sites). They used to read
  `enc_mu(h)` directly, which under this latent is an untrained head — it would
  have decoded an arbitrary vector and looked like a merely poor reconstruction.
  `reconstruct_predictive` likewise draws Dirichlet, not `reparam`.
- **Refused, loudly:** `free_bits` (no per-dimension Gaussian KL — and because
  DM/DTM/PLN assign `self.free_bits` *after* `super().__init__()`, the real
  guard is in `_u_prior_kl`, which fires at step 0), `enc_cov != "diag"` (a
  Gaussian posterior covariance), and the VampPrior wrapper (its delta identity
  subtracts a Gaussian `kl_u`).
- A Gaussian checkpoint will not load into a Dirichlet model or vice versa
  (`u_dirichlet.*` keys); `tests/test_dirichlet_prior.py` pins all of the above
  plus simplex support, the KL against `torch.distributions`, that the isotropic
  arm has no trainable prior while the learned one moves under Adam, and that
  the Gaussian default is bit-identical.

The sweep is `gen_latent_configs.py --arms udir1,udirlearn` →
`configs/treevae/sec331_udir/{cmd,hmc}` (36 cells = 2 arms × 6 families × 3
cohorts), run by `experiments/sec331_udir_{cmd,hmc}.sbatch`. It answers
thesis.tex sec:prior's TODO about "matched alternatives to the Gaussian
construction such as a Dirichlet latent parameterization". **Emit new arms with
`--arms` to their own root:** a plain `--stage u` regeneration now writes 252
configs, more than `sec331_latent_{cmd,hmc}.sbatch`'s baked-in 144/72 arrays.

## Encoder posterior covariance (`enc_cov`) — implemented, not swept
`q(u | x, s)` is a per-sample (amortized) DIAGONAL Gaussian by default in every
family — `enc_logvar(h)` gives each sample its own variance per latent
dimension. `enc_cov` ("diag" default | "lowrank" | "full", `enc_cov_rank`) adds
correlated posteriors: "lowrank" is `Sigma = L L^T + diag(var)`, "full" is
`Sigma = C C^T` with C lower-triangular. Both nest "diag" exactly at a zero
factor, and both factor heads are zero-initialised so training STARTS
mean-field. Refused with `free_bits` (no per-dimension KL once Sigma has
off-diagonals) and with a learned `u_prior` (its entropy term assumes
mean-field). KL checked against `torch.distributions.kl_divergence` and the
sampler against its own Sigma by Monte Carlo in `tests/test_enc_cov.py`.
**Not an axis of the sec331 sweep** — the diagonal default is used everywhere.

## Common workflows
```bash
PY=/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python   # env with torch/pandas/ete3

# regenerate the config matrix (do this after editing gen_configs.py)
$PY experiments/gen_configs.py            # writes configs/treevae/gold/
$PY experiments/gen_configs.py --list     # dry run: print the matrix
$PY experiments/gen_configs.py --set best # the per-family best-known cells (21)
$PY experiments/gen_configs.py --set psicov  # diag vs graphical-lasso node covariance (12)
$PY experiments/gen_configs.py --set n1000   # every model x cohort at N=1000 (108)

# train + score one cell, which is how every h^2 in this file was produced
$PY experiments/train_treevae.py --config configs/treevae/best/combined4_best_dtm_elbo.json
$PY experiments/score_one.py     --config configs/treevae/best/combined4_best_dtm_elbo.json
$PY experiments/scoreboard.py    --set all   # rank everything scored so far

# train one cell
$PY experiments/train_treevae.py --config configs/treevae/gold/combined4_ltn_elbo.json
$PY experiments/train_mbgan.py   --config configs/treevae/gold/combined4_mbgan.json

# quick smoke run (few epochs on a subset)
$PY experiments/train_treevae.py --config configs/treevae/gold/combined4_dm_elbo.json \
    --epochs 5 --subsample 3000 --out-dir outputs/_smoke/x

# override the objective / conditioner from the CLI
$PY experiments/train_treevae.py --config <cfg> --loss-mode elbo_mrvi --kl-z-weight 1.0
$PY experiments/train_treevae.py --config <cfg> --uz-type mhattn
$PY experiments/train_treevae.py --config <cfg> --unconditional

# evaluation
$PY experiments/evaluate_treevae.py --run outputs/gold/combined4/combined4_ltn_elbo \
    --top-batches 4 --mode vamp
$PY experiments/evaluate_suite.py --runs "<runA>,<runB>" --out-dir outputs/gold/_suite
$PY experiments/uz_penalty_plot.py --run <run>          # the batch-effect magnitude
$PY experiments/sparsity_analysis.py --run <run>

# held-out replicates (see "Held-out evaluation")
$PY experiments/gen_holdout_configs.py --check       # 4,250 configs, counts only
$PY experiments/holdout_aggregate.py                 # five-seed test-set means
$PY experiments/render_current_ch3_tables.py --holdout

# tests (non-zero exit on failure)
$PY tests/test_models_smoke.py && $PY tests/test_likelihoods.py && $PY tests/test_uz_modules.py

# cluster: the whole matrix as one SLURM array
./sync_to_dsi.sh
ssh dpurizhansky@login.ds.uchicago.edu 'cd ~/microbiome && sbatch experiments/gold.sbatch'
./sync_from_dsi.sh                       # outputs/ only; never touches src/
```

## Model details
- **Tree-ratio transform (LTN):** strictly-binary pruned tree → K−1 interior nodes;
  at each node A, θ(A)=σ(ψ(A)) is the left-child count fraction. The likelihood is
  the binomial NLL **summed** over nodes (`ltn_log_likelihood`) — this sum is
  exactly the flat Multinomial kernel of the tree-implied proportions, verified in
  `tests/test_likelihoods.py`. Generation inverts it
  (`tree_ratio_to_proportions`).
- **ψ is a DRAWN MVN, not a point (default changed 2026-08-23):** `tree` decodes
  the mean and carries a low-rank covariance of the tree-log-ratio transformed
  composition, `psi = mu_psi(z) + eps`, `eps ~ N(0, L Lᵀ + diag(d))`. See
  "LTN's ψ: the default is stochastic" below.
- **VAE:** encoder feature is the smoothed empirical log-odds ψ̂ (tree models) or
  CLR (flat models); the encoder FiLM-conditions on the batch, the decoder does
  not. Latent u ∈ R^L (default 8/12/16 by cohort size), Gaussian prior.
- **Batch-free space:** `reconstruct(counts, s, cov_free=True)` decodes the
  posterior-mean u without the u→z residual. This is **exact**, not an
  approximation: the decoder is covariate-free, so nothing batch-specific can
  reach the composition except through the residual that was skipped. On a
  3-epoch combined4 LTN run the batch silhouette goes 0.028 (real) → −0.005
  (batch-free compositions) → −0.041 (u latent).
- **Batch-effect signature:** `model.covariate_effect_matrix(model)` returns an
  `(n_levels, d)` matrix — the mean `eps` each batch induces over a shared
  reference population of prior u draws (MrVI's counterfactual convention). This
  replaced the retired per-batch random-effect posterior means and drives both
  `evaluate_treevae.py`'s clustering view and the dashboard's Batch-effect tab.
- **Zero-inflation gate:** a per-taxon, per-batch gate π(s)=σ(bias + batch term)
  (`model._ZeroInflationGate`; reads only s, never z — abundance-independent).
  Config key `zero_inflated`; `hurdle_gate` is a legacy alias. It is a genuine
  MIXTURE likelihood (`components.zero_inflated_presence_log_prob`), not a
  decoupled auxiliary loss: an observed zero can come from *either* the structural
  -zero component or the abundance likelihood naturally landing on zero,
  `log P(x_k=0) = logaddexp(log π_k, log(1−π_k) + N·log(1−p_k))`. The abundance
  term is untouched, so this only adds the *incremental* zero-inflation cost.
  - **`zi_mode`** (`per_sample` default | `batch_wide` | `batch_binom`), all three
    implemented once in `model._zi_gate_mask` so they behave identically across
    likelihood families:
    - `per_sample` — the LEARNED gate above, independent Bernoulli draw per sample.
    - `batch_wide` — DETERMINISTIC (n_batches, K) "was taxon k ever detected in
      batch b" lookup (`bundle["batch_taxon_present"]`). No parameters, no draw.
      Saturates to a no-op on few-batch cohorts (one nonzero sample suffices).
    - `batch_binom` — keep taxon k with probability equal to its EMPIRICAL
      detection frequency in batch b (`bundle["batch_taxon_prev"]`). Never
      saturates, and having no free parameter it cannot drift upward the way the
      learned gate does.
  - **Which family needs it:** the conjugate DM/DTM likelihoods already reproduce
    real sparsity on their own, so a gate on top double-suppresses — the GOLD
    configs set `zero_inflated=false` for `dm`/`dtm`. **LTN joined them on
    2026-08-23**: its ψ is now a drawn MVN, so the covariance supplies the
    dispersion and the gate became the redundant half of a substitute pair (see
    "LTN's ψ: the default is stochastic"). `ln` still has no sparsity mechanism
    of its own — it remains a point decoder — so it keeps `per_sample`. `ltn_paper` is gate-free by construction and raises if asked
    otherwise.
- **`sn_head_weight`** (default 0, off): an optional `Linear(latent_dim,
  n_levels)` head predicting the batch from **eps** (not z — z is trivially
  predictable when the encoder conditions on s), with `sn_head_weight·CE` added to
  the loss. Its gradient resists eps collapse: whenever the MrVI penalty shrinks
  the residual, CE rises and pulls it back. Left off in the GOLD matrix so the two
  loss modes are compared cleanly.
- **Longitudinal handling (`sample_mode`):** `iid` | `moe` (mixture-of-experts —
  one shared latent draw per `subject_id`, reconstruction reweighted 1/T_n) |
  `mixed` (per-subject random intercept added to z, KL amortised over N). `moe`
  and `mixed` use a subject-level train/val split with subject-grouped batches so
  an individual's repeated samples never straddle the boundary. Singletons make
  `moe` reduce exactly to i.i.d.
- **Objective:** see "Two loss modes" above; linear KL warmup, Adam lr=2e-3 cosine
  to 0.1×, 85/15 split, early stopping.
- **Counts:** relative abundances → Multinomial(depth) per TaxaPLN. `depth` is
  either a fixed int (legacy; HMC always uses this) or `"n_reads"`, the default
  for cmd cohorts since 2026-09-02 — see below.

## Real sequencing depth (N_n) is the default for cmd cohorts (changed 2026-09-02)
Every cmd-loader cohort previously resampled EVERY row to the same fixed
`count_depth` (100,000), discarding curatedMetagenomicData's own real per-sample
depth (`sample_metadata.parquet`'s `number_reads`: mean 37M, median 30M, spans
0–476M over the full stool cohort — three to four orders of magnitude more
heterogeneous than the uniform 100k every model was actually trained on). Every
active GOLD/best cmd config (`configs/treevae/{gold,best}/`, 27 files, all
multi-batch cmd cohorts — combined4/disease_nonnewborn/healthy_nonnewborn) now
sets `count_depth: "n_reads"`, and `TreeVAEDataset.counts` is built from each
row's own real depth instead. **HMC is untouched** — `hmc.py`'s `count_depth`
stays purely numeric; this is a cmd-loader-only change.

- **`count_depth: "n_reads"`** is a config-level sentinel, not a number.
  `data.build_dataset` reads `bundle["metadata"]["number_reads"]` (index-aligned
  with every other per-row array by construction — see `load_and_preprocess`'s
  docstring) and calls `sample_counts(props, depth=depth_n)` with a per-row
  tensor; `tree.sample_counts` now accepts either a scalar or a `(B,)`/`(B,1)`
  tensor, so every other caller is unaffected.
- **Reconstruction reuses the input row's own real depth exactly** — `counts.sum
  (-1)` already equals that row's `number_reads` by construction (that's how
  `sample_counts` built it), so `reconstruct()`/`reconstruct_predictive()` need
  no new metadata: `depth = depth or counts.sum(-1, keepdim=True)` generalizes
  the OLD `depth or self.count_depth` fallback losslessly (for a fixed-depth
  cohort `counts.sum(-1)` was already always equal to `count_depth`, so this is
  bit-identical there — the change only bites when depth is real and
  heterogeneous per row).
- **Generation has no real row to reuse**, so `generate()` (prior or VAMP mode)
  draws each sample's depth from a BOOTSTRAP of its target batch's real
  `number_reads` — `model._resolve_depth` / `tree.bootstrap_batch_depth`, backed
  by a dense-padded per-batch pool (`bundle["batch_depth_pool"]` +
  `batch_depth_pool_n`, the real per-batch count so the bootstrap index never
  reads the padding). Chosen deliberately over a single fixed reference depth:
  generated depth heterogeneity should match the real batch's, the same way
  generated batch/taxon structure already does. `MBGAN` — the one model family
  outside `_CovVAEBase` — carries its own copy of these two buffers, since it
  has no `reconstruct()` (no encoder) and only ever needs the generation branch.
- **A QC floor, `min_real_depth` (default 10,000), drops near-zero-depth rows**
  before every cohort-defining filter (so a dropped row can't inflate a study's
  participant count either) — same spirit as HMC's own `min_depth`. Measured:
  4 of 22,584 stool samples have `number_reads` under this floor (all
  `MetaCardis_2020_a`, all exactly 0 reads); the lowest genuine value in any
  active GOLD cohort is `HMP_2019_ibdmdb` at 17,044. Gated on
  `count_depth=="n_reads"` only — zero behavior change for fixed-depth cohorts.
- **float32 precision at these depths is fine, measured.** `sample_counts`'
  Binomial cascade is exact in principle but float32 loses exact-integer
  representation above 2²⁴ (~16.7M); at a 476M-read row the max observed
  row-sum drift is ~64 reads (relative error ~1.3×10⁻⁷), never negative, never
  NaN — inconsequential for richness/CLR/any downstream metric.
- **Every existing checkpoint reloads unaffected.** `batch_depth_pool(_n)` are
  `persistent=False` buffers (the `batch_taxon_present`/`batch_taxon_prev`
  convention) — recomputed from the bundle at every `build_vae`/`build_model`
  call, never read from a saved `state_dict`. A model built with a plain int
  `count_depth` gets an unused placeholder pool and behaves exactly as before;
  verified byte-identical (fixed depth in, fixed depth out, same reload path).

## LTN/LN proportions are genuinely stochastic given (z, eps) (changed 2026-09-02/03)
Both `tree` (LTN) and `flat` (LN) gained a `psi_dist`/`logit_dist` axis
(`"legacy"`/n·a | `"gaussian"` | `"dirichlet"`, `TreeRatioVAE`/`FlatVAE` in
model.py) controlling what the node log-odds / flat logits actually ARE,
downstream of the decoder mean:
- `"legacy"` (`tree`'s old-only option) — `psi = mu(z) [+ eps]`, a plain sum:
  **deterministic** once `(z, eps)` are fixed, despite `eps` being a genuine
  variational latent with its own posterior/prior/KL.
- `"gaussian"` — a fresh two-stage draw, `psi ~ N(mu(z,eps), Sigma(z,eps))`
  (`_ConditionalOutputCov`): mean and covariance are deterministic given
  `(z, eps)`, but the realized `psi`/props are not (independent reparameterized
  noise every call, training included).
- `"dirichlet"` — reuses TreeDMVAE/FlatDMVAE's own Beta-Binomial/
  Dirichlet-Multinomial machinery as the output layer: closed-form marginal at
  training time, a genuine `Beta`/`Dirichlet` draw at generation time.

`psi_eps_to_mlp`/`logit_eps_to_mlp` controls whether `eps` is concatenated into
the conditioning vector feeding that head (mean/cov, or the Beta/Dirichlet
concentration), not just `z` — measured to actually move the decoded mean
(`|mean(eps=0) − mean(eps=5)| ≈ 1.8` when on, `0` when off).

**`loader.py`'s `model_extras()` now defaults `psi_dist`/`logit_dist` to
`"dirichlet"` and `psi_eps_to_mlp`/`logit_eps_to_mlp` to `True`** for every cmd
config that stays silent on these keys — a config that names them itself is
untouched, and every existing checkpoint still reloads exactly (the reload path
infers the effective flags from the saved `state_dict`, same mechanism as
`psi_explicit_effects`'s own 2026-08-23 default flip). Verified directly: fixed
`(z, eps)`, repeated `_gated_props` calls — `"legacy"` gives std 0.000000 across
draws, `"dirichlet"` gives 0.06–0.12 for both families.

**`zero_inflated` was left on and had to be corrected (2026-09-04).** The GOLD/
best configs' `zero_inflated: true` predates the dirichlet default and was never
revisited when it landed — so LTN/LN briefly ran with an external gate stacked
on top of a decoder that now supplies its own dispersion, the exact
double-suppression this project's own dm_tree/dm_flat GOLD cells were already
set `zero_inflated: false` to avoid. Measured on `combined4` before the fix:
generated richness 17.5–23.7 for LTN and 33–35 for LN against a real 57.3 (30–41%
and 58–61%), `h²` pinned at 0.19–0.24 for LTN — close to the 0.293
disjoint-supports ceiling. All 27 GOLD/best configs' `tree`/`flat` cells now set
`zero_inflated: false` explicitly (mirroring dm_tree/dm_flat's own precedent,
not a new code-level default).

## Adversarial batch-invariance penalty on u (added 2026-09-04)
`u_adv_weight` (default 0, off) adds an ABACO-style penalty to every VAE
family's `elbo()` (shared in `_CovVAEBase`, so `tree`/`flat`/`dm_tree`/
`dm_flat`/`ltn_cov`/`ln_cov` all get it uniformly — `u` and the batch `s_n` are
common across every model): a small classifier (`model._BatchDiscriminator`,
`u_adv_hidden`/`u_adv_n_layers`) predicts the batch index from `u`, routed
through a gradient-reversal layer (`model.grad_reverse`, strength
`u_adv_grl_lambda`, standard Ganin & Lempitsky 2015 DANN) before the
classifier. One joint backward pass, one optimizer: the discriminator's own
weights get its true gradient (it keeps trying to get better), while the
gradient flowing back into `u` is negated, so the encoder is pushed to make
batch *harder* to read from `u`. `u_adv_ce`/`u_adv_acc` are logged in
`diag_dict` — falling `u_adv_ce` means the penalty is failing, not succeeding;
`u_adv_acc` near chance is the target.

**Distinct from `sn_head_weight`, not a variant of it.** `sn_head` reads `eps`
and is added un-reversed, to *resist* eps collapse (make batch more predictable
from the residual, the opposite target). This reads `u` — the latent the
project's own conditioning contract already claims is batch-corrected "by
construction" via the encoder FiLM + u→z residual design — through the GRL, to
make batch actively *less* predictable from it. They sit on opposite ends of
the same u→z split.

**Why it's worth having**, given the "by construction" claim: that guarantee is
architectural, not loss-enforced, and the dashboard's own classifier-test page
already documents cases where it doesn't hold (LTN's `u` reads at 13.5x chance
on `healthy_nonnewborn` — "Why LTN is not the gold standard," above). This
penalty makes batch-invariance of `u` part of the objective directly, for
models/cohorts where the architecture alone isn't enough.

**Not a revival of the archived adversarial mechanism.** `taxapln_adv.py`/
`adv_batch_loss`/the old gradient-reversal layer (see "What was archived",
`archive/batch_second_step`) fought batch effects out of a covariate
*-conditioned decoder* path this project no longer has. This one targets `u`
under the *current* covariate-free-decoder contract — a materially different
mechanism aimed at a different latent, not the old one brought back.

Verified directly: forward is identity, backward negates by `u_adv_grl_lambda`;
the discriminator's own weight-gradient is bit-identical with or without the
GRL (only `u`'s gradient is affected); `u`'s gradient is the exact negation of
what plain (non-reversed) cross-entropy minimization would give; `u_adv_weight
=0` leaves `model.u_disc is None` and the term at exactly 0 (bit-identical to
before this existed). Trained 60 steps on a toy batch: discriminator accuracy
moves from 0.500 toward chance (0.438, chance=0.333) even while the
discriminator keeps learning — the encoder is actively winning ground back, the
correct qualitative signature of the adversarial dynamic (a discriminator with
no opponent would only climb, never fall, against a static target).

## PaperLTN (Wang, Mao & Ma, arXiv 2106.15051)
The paper's two defining pieces are (1) a logistic-NORMAL prior on the node
log-odds with a FULL cross-node covariance — what captures taxa covariance a
Dirichlet-tree's diagonal dispersions cannot — and (2) a MULTINOMIAL count
likelihood factorised into a Binomial at every interior node. `PaperLTN` implements
both, in the paper's own parameterization:

    eps_i ~ N(0, Sigma),  Sigma = L Lᵀ + diag(d)
    psi_i = mu0 + cov_effect[s_i] + subj_re[g_i] + eps_i
    x_i | psi_i = product of Binomial splits down the tree

plus the mixed-effects mean structure of the paper's `ltnme()` wrapper. Inference is
variational rather than the paper's blocked Pólya-Gamma Gibbs (see `ltn_pg.py` for
that sampler), but the model family stays exactly in node-space: the mean is linear
in ψ and there is no zero-inflation gate. Because the mean model is linear there is
no u→z conditioner, so `uz_type` does not apply and the two loss modes coincide.

`mu0` is initialised from the empirical mean ψ (`mu0_empirical_init`, default on):
the paper's mean node log-odds IS the empirical mean, extreme at ancestral nodes,
which is what produces within-OTU sparsity (sec 5.6). A zero-init `mu0` never
learns those extremes, so generated ψ stays under-dispersed and richness overshoots.

**Where the cross-node correlation lives:** MaStatLab/LTN's `ltnme()` real-data
defaults are `r=0` (no low-rank factor on the residual — eps is per-node diagonal)
and `reffcov=2` (the SUBJECT random effect gets a graphical-lasso-shrunk precision
matrix, correlated across nodes). Here `psi_cov` (eps) defaults to low-rank+diagonal
(`ln_rank`) and `subj_re` to plain diagonal (`subj_re_rank=0`) — the reverse. A full
graphical-lasso prior is out of scope for a variational model, but
`subj_re_rank>0` gives `subj_re` the same low-rank+diagonal machinery, so configs
that want the reference's actual layout can set `ln_rank=0` + `subj_re_rank>0`.

## LTN's ψ: the default is stochastic (changed 2026-08-23)
`tree` / `TreeRatioVAE` now models the tree-log-ratio transformed composition as
an MVN whose **mean and low-rank covariance are both estimated**:

    psi = mu_psi(z) + eps,   eps ~ N(0, L Lᵀ + diag(d)),   rank r = 8

Before this, `psi_explicit_effects` defaulted to `false`, so ψ was `mu_psi(z)`
exactly — a point, not a draw. That made the model tagged `ltn` a bottlenecked
point decoder rather than a logistic-tree-normal: all per-sample variability
passed through the L=8–16 dimensional latent, and generated effective rank tracked
`latent_dim` almost exactly (5.14 at L=8 against a real 25–32). **The conjugate
siblings never had this problem** — `TreeDMVAE.decode` emits the Beta parameters
`(a, b)` from z and then *draws* `theta ~ Beta(a, b)`, so `p | z` is stochastic
there. The old default made "LTN vs DTM" partly a comparison of stochastic against
deterministic decoding rather than of the two likelihoods.

**Scope — `tree` only.** `dm_tree` gets dispersion from its Beta draw, and
`tree_ln` / `ltn_mn` / `ltn_cov` each already carry their own ψ-space covariance;
in all four a second additive residual would double-count. `TreeDMVAE` subclasses
`TreeRatioVAE`, so the flip is keyed on `model_type == "tree"` in
`loader.build_vae`, not on the class default.

**`psi_cov_effect` stays OFF.** It rides on the same flag and would add a per-node
batch embedding to the decoder, breaking the conditioning contract (the decoder is
covariate-free, which is what makes decoding `u` an EXACT batch-free view). Batch
still reaches ψ only through the u→z residual. A config that sets
`psi_explicit_effects` *itself* keeps the historical `true` default, so the 36
existing configs that do so are bit-identical.

**Old checkpoints still load.** `build_model` raises on any state-dict mismatch,
so a run trained under the old default would have failed to reload against the
new one. `loader._psi_flags_from_state_dict` now reads `psi_explicit_effects` /
`psi_cov_effect` off the saved weights (`psi_residual.*`, `psi_cov_effect.*`)
whenever the config is silent, making reload exact under either default. Verified
against every `tree`/`dm_tree` checkpoint on disk: 813 runs (165 deterministic,
413 stochastic, 235 dm_tree), zero mismatches.

**The zoo / unified VAE row is pinned deterministic** (`build_zoo` sets
`psi_explicit_effects: false` explicitly). That row is *defined* as "ψ
deterministic given z" — it is the contrast against the paper and Gibbs rows,
whose ψ is a stochastic latent. Inheriting the new default would collapse the
three-row comparison into three stochastic rows.

**The gate goes off with it (`zi=False` for `ltn`).** The gate and the ψ
covariance are **substitutes** — both exist to supply the per-sample dispersion a
point decoder lacks — so stacking them over-disperses. Nearest existing combined4
runs (`ltnreg`, rank 32/64, `psi_cov_effect` on, `elbo_mrvi`):

| combined4 | ψ deterministic | ψ stochastic |
|---|---|---|
| gate ON (`per_sample`) | 0.0139 | 0.1159–0.1187 |
| gate OFF | 0.2330 | 0.1849–0.1880 |

With a point decoder the gate is worth ~17x and is the only dispersion source
available; with a drawn ψ the ordering reverses and the gate costs ~1.6x. So the
`ltn` matrix entry is now `zi=False`. **`ln` (`FlatVAE`) keeps its gate** — it is
still a point decoder, and nothing about this change touches it. Neither arm of
the 2x2 has been measured at the exact new cell (rank 8, `psi_cov_effect` off,
`elbo`); those four numbers are the closest evidence, not a substitute for it.

## LTN node covariance: diagonal vs graphical lasso
**Where this lives (changed 2026-08-21).** The covariance is a knob on
`TreeRatioVAE`, not a separate model. `psi_explicit_effects=true` plus:

| `psi_cov` | prior on eps | params | notes |
|---|---|---|---|
| `"lowrank"` (default) | Σ = L Lᵀ + diag(d) | K·r | the original; the only mode with a branch-length prior, `log_prob()` and the isotropy penalty |
| `"diag"` | Σ = diag(d) | K−1 | independent splits. **Numerically identical to `lowrank` at rank 0** — asserted in `tests/test_likelihoods.py` — named separately so a config can say what it means |
| `"glasso"` | Ω = A Aᵀ, + L1 | ~K²/2 | full precision + Wang (2012) shrinkage, strength `glasso_lambda` |

`psi_cov_effect` (default `true`) separately controls the additive per-node
batch embedding that `psi_explicit_effects` also switches on. The covariance
experiments set it **false**, so batch reaches ψ only through the u→z residual
and the arms differ in the covariance alone.

`LTNCovVAE` is kept only so checkpoints trained before this consolidation still
load (its params are `psi_cov.*`, `TreeRatioVAE`'s are `psi_residual.*`).
`TreeRatioVAE(psi_explicit_effects=True, psi_cov=m, psi_cov_effect=False)`
reproduces `LTNCovVAE(psi_cov=m)` exactly — same parameter count, same
state-dict structure, bit-identical loss — and that equivalence is pinned by a
test so the two cannot drift.

`ltn_cov.py` / `LTNCovVAE` runs the LTN paper's central argument — that what
separates LTN from DTM is the CROSS-NODE covariance of ψ — as a controlled
two-arm experiment. Both arms share the identical encoder, `mhattn`/`n_ctx=4`
u→z batch residual, covariate-free decoder and tree-multinomial likelihood, and
both are **gate-free by construction** (the constructor refuses
`zero_inflated=true`), because the point is to test the paper's sec-2.4 claim
that cross-sample variation in ψ supplies the zeros on its own.

    psi_i = mu_psi(z_i) + eps_i,   x_i | psi_i = Binomial splits down the tree

| `psi_cov` | prior on eps | free params | what it is |
|---|---|---|---|
| `"diag"` | N(0, diag(d)) | K−1 | **light**: independent splits — DTM's own covariance budget, with a Gaussian instead of a Beta |
| `"glasso"` | N(0, Ω⁻¹), Ω = A Aᵀ | ~K²/2 | **heavy**: full precision + the paper's L1 shrinkage |

The precision (not the covariance) is parameterized, because that is what makes
the paper's prior expressible: gLasso shrinks entries of **Ω**, and ω_jj′ = 0 is
conditional independence of nodes j and j′. It also keeps every ELBO term exact
and inverse-free — the KL touches only `diag(A Aᵀ)`, `‖Aᵀμ‖²` and `Σ log diag A`.
`glasso_lambda` is Wang (2012)'s λ; the penalty is
`λ·Σ_{j<j′}|ω_jj′| + (λ/2)·Σ_j ω_jj`, amortised over N (so λ means the same thing
on every cohort) and applied **outside** the β/kl_warmup schedule.

**The two arms nest exactly**: zeroing A's strictly-lower triangle makes glasso
equal diag node-for-node, so an h² gap is attributable to cross-node correlation
and nothing else. `tests/test_likelihoods.py` asserts that, plus both KLs against
`torch.distributions`, `sample_prior`'s covariance, and the penalty formula.

**Deviations from the paper, both deliberate:** inference is variational, so the
gLasso prior is a differentiable MAP penalty rather than Wang (2012)'s block
Gibbs update (that sampler is `ltn_pg.py`); and the mean model is the neural
decoder with the MrVI u→z residual, not the paper's linear `α·s + βᵀz`
(that model is `ltnpaper.PaperLTN`).

### Measured: correlation helps, but does not replace the gate
combined4, `--set psicov`, converged (138–155 epochs, early stopping). Real
richness 61.8 of K=149:

| arm | h² | generated richness |
|---|---|---|
| `diag` | 0.2334 | 138.1 (2.23× real) |
| `glasso` λ=1 | 0.1694 | 119.5 (1.93× real) |
| `glasso` λ=10 | **0.1667** | 117.6 (1.90× real) |
| `glasso` λ=100 | 0.1841 | 117.5 (1.90× real) |

Cross-node correlation is worth a real ~1.4× on h² and pulls richness from 2.23×
to 1.90× real, and the λ ladder brackets correctly (λ=100 over-shrinks). But the
paper's sec-2.4 claim does **not** hold on this data: neither arm gets near real
sparsity, and both sit 300–450× worse than gated LTN on the same cohort
(0.00052) and near the 0.293 disjoint-supports ceiling. This reproduces the
existing gate-ablation finding — removing the gate is catastrophic, and a
*full* ψ covariance does not rescue it any more than the low-rank one did
(h²~0.24, `ltnreg_matrix()`). The λ=10 cell is the best gate-free LTN measured
here; it is still not competitive with DTM (0.000136).

### Σ(z) (`psi_hetero`): the low-rank factor was DEAD until 2026-08-23
`psi_hetero=true` decodes the covariance per sample —
`Sigma(z) = L(z)L(z)ᵀ + diag(d(z))`, `model.HeteroLowRankCov` — so LTN stops
being homoscedastic and an LTN-vs-DM comparison is finally between two
heteroscedastic models. It was **silently diagonal**: `__init__` zero-initialised
the whole `prior_head`, including the rows that emit `L(z)`, and L enters the
Woodbury KL only through `L Lᵀ` — every term is degree ≥2 in L — so `dKL/dL` is
**identically zero at L=0**. Zero-init was therefore a permanent fixed point, not
a warm start, and the model trained `Sigma(z) = diag(d(z))` throughout.

**Every affected run on disk was hit: 134 of 134** trained `psi_hetero` runs with
rank>0 have `max|L| == 0.0` **exactly** — the whole `sigz` hetero `lowrank` and
`full` arms across all cohorts, plus the `outputs/playground` LTN runs. So the
sweep that exists to ask "does amortizing Σ close the LTN/DM gap?" only ever
amortized the *diagonal*, and its `lowrank`/`full` hetero cells are
indistinguishable from its `diag` hetero cells by construction. **Anything
resting on a hetero low-rank/full result must be re-run.**

`psi_cov="full"` + `psi_hetero=true` is the same class at `rank=n_nodes`, so it
was hit too. `psi_cov="full"` + `psi_hetero=false` is a *different* module
(`GLassoNodeCov` at λ=0) and was never affected — its off-diagonals sit in the
degree-1 term `‖Aᵀμ‖²`, which is exactly why that class can zero-init safely and
this one cannot. `GLassoNodeCov`'s docstring already spelled out the distinction.

**The fix** initialises only the L rows of `prior_head` small-random
(`L_INIT_SCALE=0.01`, weight std scaled by `1/sqrt(dec_hidden)` so `L(z)` entries
are ~`init_scale` at any decoder width; bias at `init_scale` so `L(z)` stays
nonzero even against an all-zero hidden state), leaving the log-d rows at zero.
At init the low-rank contribution to `diag(Sigma)` is ~1e-3 against a diagonal of
1, so the symmetry is broken without disturbing the conditioning. Pinned by
`tests/test_likelihoods.py` section [5], which asserts L is nonzero at init, that
the KL gradient reaches the L block, and that L *moves* under 50 Adam steps.
State-dict shapes are unchanged, so old checkpoints still load — they just still
carry L=0.

Measured, vatanen (`sigz_nogate_lowrank_het`, N=212, K=90, 89 nodes; both arms
early-stopped well inside their epoch cap, so the budgets are comparable):

| | L dead (before) | L learned (after) |
|---|---|---|
| `max|L|` | **0.000** | 2.269 |
| eff. rank of `p(eps|z)` | 43.40 | **6.55** |
| eff. rank of aggregate posterior `q_agg` | 4.35 | 5.53 |
| top-3 eigenvalue share, `p` / `q_agg` | 0.17 / 0.76 | **0.59 / 0.62** |
| ‖Σ_p − Σ_qagg‖_F / ‖Σ_qagg‖_F | 1.141 | **0.499** |
| h² (`rdr_hellinger2_equal_batch`) | 0.2067 | **0.0573** |
| MMD² equal-batch | 0.1864 | 0.1136 |

The generative prior's geometry now matches the aggregate posterior's instead of
spreading variance near-isotropically over all 89 nodes, and h² improves 3.6x.
Note the old run had the BETTER val ELBO (283,896 vs 290,867) — a diagonal Σ(z)
fits the per-node marginals fine and gets the joint wrong, which is precisely why
this went unnoticed.

**It does not fix sparsity.** On that gate-free arm generated richness is 86.4
against a real 33.4 (count-level zero fraction 0.040 vs 0.629), essentially
unchanged by the fix. The LTN sparsity deficit is a separate problem — the
aggregate posterior `q(eps|x)` itself already under-produces zeros, before
`p(eps|z)` is involved at all — and is not addressed here.

`psi_iso_weight` now raises under `psi_hetero` instead of dying on an
`AttributeError` at the first training step: `isotropy_penalty()` shapes the
spectrum of ONE global L and `HeteroLowRankCov` has no such thing. No config
combined them.

## DTM
**DTM** (`dm_tree` / `TreeDMVAE`) — the Dirichlet-tree multinomial *likelihood*
inside the VAE. Each interior node carries a Beta(a,b); the split is
Beta-Binomial; the product down the tree is a Dirichlet-tree on the leaves.
`free_bits` (default 0) floors kl_u per latent dimension: this model's
overdispersion can explain most variability with no per-sample z at all, and it
collapses without the floor.

(DTMM, Mao & Ma arXiv 2008.00400 — a DP-mixture CLUSTERING variant easily
confused with DTM by name — was archived 2026-08-20; see "What was archived".)

## MB-GAN
`MBGAN` — WGAN-GP over CLR-space compositions (Rong et al. 2021). Two deliberate
deviations from the published model, both documented in the module: (a) a
conditioning embedding on the batch, without which it could not be compared
per-batch against the conditional models; (b) the critic reads centred-log-ratio
coordinates rather than raw proportions, which is the standard compositional
geometry and keeps the gradient penalty well-scaled on the simplex. Everything
else follows the paper — Wasserstein objective, λ_gp=10, n_critic=5, softmax
output. `unconditional=True` drops the embeddings entirely, giving the paper's own
unconditional model.

(TaxaPLN, arXiv 2507.03588 — a DIFFERENT paper from the PLN-Tree implemented
above, arXiv 2406.17361 — and its tree-free ablation sibling FlatPLN were
archived 2026-08-20; see "What was archived". That archived family had its own
rank-level machinery and GRU-ladder posterior; the active `pln_tree` is a fresh
implementation against the binary phylogeny, not a revival of it.)

## Dashboard
`dashboard/app.py` + `dashboard/lib/`. Pages: Data · Trees · Alpha diversity ·
Beta diversity · **Latent (u/z)** · Classifier test · MMD² · RDR · Training curves ·
Evaluation plots · Run control.

The **Latent** page is the single place for everything latent-related, with four
tabs — the retired "Batch (z/v)" and "Batch-free space" pages were folded into it,
since with one covariate there is no second latent axis to show:
1. **PCA (real vs generated)** — u and z, real overlaid with covariate-matched
   generated samples.
2. **Predict covariate (classifier test)** — MLP AUC for a chosen covariate from u
   vs z. The headline check is BATCH: AUC on u should sit near chance AND be
   clearly lower than z's. "Near chance" is conditional, not absolute — it only
   holds when batch and phenotype are independent in the cohort being read. Where
   a study is skewed toward one disease, u is SUPPOSED to keep that biology, so
   some batch-predictability from u is inherited real signal, not leakage. The
   page shows `models.batch_phenotype_association` (bias-corrected Cramér's V
   between the batch column and `disease`) next to the AUC for exactly this
   reason — read the two together, not the AUC against a flat chance line.
   Phenotype columns are metadata the model never saw, so signal there is
   inherited from the composition, not from conditioning. A DM/DTM run trained
   WITHOUT `free_bits` fails this check (batch reads at 1.8-4.8x chance from u,
   on cohorts where batch↔disease association is itself low) — see "The
   gold-standard model".
3. **Batch-free space** — real compositions vs the batch-free view, coloured by
   batch, with batch silhouettes. Exact for encoder models (decode u); models
   without an encoder fall back to their own decomposition (LTN-PG mixed-effects
   residual) or, for MB-GAN, an honestly-labelled best-effort generated sample at
   a reference batch.
4. **Batch effect** — per-batch ‖eps‖, the batch × batch counterfactual distance
   matrix, and the ranked table, from `covariate_effect_matrix`.

Phenotype metadata is retained throughout for colouring, filtering and scoring.

**Generation: a priori vs a posteriori (`gen_mode` + `n_draws`).** The shared
`model_comparison_controls` block — so Alpha, Beta, Latent, Classifier test,
MMD² and RDR each get their own independent copy — now offers three ways to draw
the latent that gets decoded, plus a **Draws / real sample** count:
- **`prior`** (a priori) — `u ~ p(u)`, decoded at the target level. No real
  sample enters; this is the model's ambient generative distribution and the
  only mode that answers "can it generate a cohort from scratch".
- **`posterior`** (a posteriori) — each MATCHED real sample is encoded and
  `n_draws` fresh `u ~ q(u|x,s)` are drawn and decoded under that sample's OWN
  level, via `model.reconstruct_predictive` (the same draw the Alpha page's
  zero-structure PPC already used, now available to every plot). Paired
  row-for-row with the real cohort, so it measures RECONSTRUCTION, not
  generation — read it next to `prior`, never instead of it.
- **`vamp`** (unchanged default) — encode a RANDOM real sample and decode it at
  the TARGET level: the counterfactual "what would this sample look like in
  study b". Posterior-seeded but unpaired.

`n_draws` is the draws per matched real sample: literally `n_rep` under
`posterior`, a plain size multiplier on the (unpaired) cloud under
`prior`/`vamp`. **`models.gen_pooled` returns its rows REPLICATE-MAJOR** — the
generated array is `n_draws` stacked copies of `real_pooled`'s ordering — so any
per-real-row array (batch labels, metadata, a group mask) realigns with a plain
`np.tile(x, n_draws)`, which is exactly what `gen_batch_labels`, `latent_gen`
and the group-separation C2ST do. `n_draws=1` is bit-identical to the previous
implementation for `prior`/`vamp`, so nothing already measured moves. MB-GAN has
no encoder, so `posterior` degrades to `prior` there the way `vamp` already did;
the UI says so rather than letting it pass silently.

**`n_draws > 1` is not free on every page**, and each says so inline: **RDR**'s
H² is defined against the 50/50 mixture `m = (p+q)/2` which `run_rdr` realises
as the unweighted real ∪ generated pool, so extra draws tilt `m` toward `q` and
the number stops being comparable with the scoreboard or with anything in this
file — keep draws at 1 for a reportable H². **C2ST** balances every group to the
smallest, and **MMD²** caps each side at `cap`/group, so on both the extra draws
change which generated rows are used, not how many.

**One observation per subject (viewing filter).** Both filter expanders — the
model-free `filter_controls` and the model-overlay `model_filter_spec` — carry a
seeded "drop repeats at random" checkbox that thins the cohort to one sample per
**(batch, `subject_id`)**, the dashboard-side analog of the training config's
`one_per_subject`. Keyed on the PAIR, not the id alone: cMD ids are study-local
and 22,584 samples carry 14,855 distinct ids against 15,076 distinct (study,
subject) pairs. Drawn LAST, inside the already-filtered cohort (so a subject is
lost only when none of their samples pass, matching training's
`dedup_before_cohort_filter=False`), and on the model tabs the per-batch
generated count follows the deduplicated real count automatically because
`models._cohort_mask` sizes generation off the same mask. cMD only — HMC has no
per-sample subject id and the control says so instead of silently no-op'ing.
Helpers live in `dashboard/lib/io.py` (`one_per_subject_mask` / `_keep`).

**Finding a run you just trained.** Every model picker offers **Browse by →
Cohort | Recently trained**. Recency mode is a flat newest-first list across all
cohorts; picking a run selects its cohort (models can only be overlaid against
others sharing taxa/batch indices) and pre-selects that run. The **Run control**
page's table is the same information for every run on disk, newest first. Both
still need a **🔄 Rescan checkpoints** after training, since the run list is cached.

## Notes
- All scripts self-configure `sys.path` (add `src/`).
- **Logging:** every train/inference/eval script calls
  `treevae.logging_utils.setup_logging`, which writes console + a timestamped
  `logs/<script>_<ts>.log` (and tees `print()`), with an env/git/config/args header
  via `log_context`. `Timer` logs block wall-time.
- `outputs/` and `archive/` are gitignored.
- Tree pruning loads the full 10,430-tip tree; the first `build_dataset` call takes ~30s.
- **HMC loading is slow** — two-pass and chunked over a 168k×4,680 table. Set
  `max_samples` in the config to cap N for a quick run.
- **Dashboard caching gotcha:** `dashboard/lib/models.find_model_runs`/`_bundle` are
  `@st.cache_data`/`@st.cache_resource`-decorated, so deleting/renaming a run's output
  directory on disk leaves a stale entry in a *running* dashboard process — it'll
  `FileNotFoundError` on `best_model.pt` rather than silently disappearing. Fix:
  click "🔄 Rescan checkpoints" (Run control page, calls `models.clear_run_caches()`)
  or restart the `streamlit run` process. The process also does NOT hot-reload edits
  to `src/` (only `dashboard/` itself is watched), so code changes there need a restart.
- **Editing `dashboard/lib/*.py` needs a restart too**, despite being watched.
  `app.py` does `from lib import (…, io, models, …)`; Streamlit's watcher drops the
  changed module from `sys.modules`, but that re-import re-fetches the submodule as
  an ATTRIBUTE of the already-cached `lib` package, which still points at the old
  module object. Symptom: `AttributeError: module 'lib.io' has no attribute
  '<the function you just added>'` from a process older than the edit. Only a
  restart (or the sidebar Server → arm + restart control) picks it up.

## What was archived (`archive/batch_second_step/`, gitignored)
The previous design corrected for batch in a SECOND step, on top of a
disease/age-conditioned model. All of it is removed from the active tree:
- `batchfree.py` — the per-model "batch-free space" dispatcher
- `batch_mode="random_effect"` — the per-batch latent r_b with its own variational
  posterior, and `re_mode="zero"` debatching
- `taxapln_adv.py`, `adv_batch_loss`, the gradient-reversal layer — adversarial
  batch invariance
- `zb_penalty` / `_apply_zv` / `_ridge_pullback` and the z/v decoder-conditioning
  stacks (`decoder_type` = film|linear|xattn1|attention|mhattn), plus the
  dashboard's Batch (z/v) page
- the `uz_type × decoder_type × batch_mode` config zoos and their
  generator/scorer/sbatch scripts
- ~200 configs that referenced any of the above
Also archived: a dated snapshot of the whole `src/` tree as it was before the
rewrite, so the old implementation stays readable.

## What was archived (`archive/legacy_20260820/`, gitignored)
Two side-explorations, disconnected from the active GOLD matrix, moved out
together on 2026-08-20:
- `src/plntree.py` (`TaxaPLN`/`TaxaPLNZI`) + `src/flatpln.py` (`FlatPLN`) — an
  architecturally independent model family (taxonomic rank levels + GRU-ladder
  posterior, arXiv 2507.03588) that was never part of `gen_configs.py`'s model
  matrix and was already excluded from the dashboard's checkpoint listing
  (`EXCLUDED_MODEL_TYPES`) before this move.
- `src/dtmm.py` (`DTMMixture`) + `experiments/train_dtmm.py` — the DP-mixture
  clustering model (Mao & Ma arXiv 2008.00400). Its removal from the *generated
  config matrix* was already decided 2026-08-17 (no `generate()`, so it can't be
  scored on h²/MMD², and was by far the most expensive cell); this just finished
  the job by moving the source itself.
- Six single-purpose evaluation scripts that were either TaxaPLN-specific
  (`evaluate_crossstudy.py`, `evaluate_downstream.py`, `evaluate_phenotype.py`,
  `summary_figure.py`) or referenced by nothing else in the repo
  (`evaluate_diversity_multi.py`, `evaluate_separation.py`).
The rank-level machinery and retired smoke-test arms were later removed from the
active shared files; their pre-prune versions remain in the dated snapshots.

## What was archived (`archive/legacy_20260823_model_prune/`, gitignored)

The active implementation is now restricted to MB-GAN, TreeRatioVAE/LTN, LN,
and neural DTM. Direct/Paper, Gibbs/Pólya-Gamma, CFM, PLN, TreeLN, LTN-MN, and
tree-free neural DM implementations and their configs were moved to a
recoverable dated archive. Historical notebooks, slides, outputs, and result
tables remain in place as evidence. See the archive's README for the inventory
and `docs/model_family_review_20260823.md` for the full result audit.

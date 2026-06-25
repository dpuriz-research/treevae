# CLAUDE.md - TreeRatioVAE

## Overview
A single generative model for microbiome relative-abundance data, built from first
principles. **TreeRatioVAE** applies the **tree-ratio transform** (binomial log-odds
splits down the MetaPhlAn3 phylogenetic tree — Logistic-Tree Normal, arXiv 2106.15051)
as its likelihood, wrapped in an amortized Gaussian VAE with **FiLM conditioning on
study/sequencing batch**, so synthetic samples can be generated for any chosen batch
(TaxaPLN-style augmentation, arXiv 2507.03588).

The prior six-model project lives untouched in `archive/` (gitignored).

## Pipeline at a glance
```
relative_abundance  ─(stool + tree-reachable taxa + prevalence≥15%)─►  130 taxa
       │                                                                      │
       ▼                                                                      ▼
 Multinomial(depth=100k) → counts          MetaPhlAn3 tree → prune → binary (129 interior nodes)
       │                                                                      │
       └──────────────► tree-ratio transform ψ̂ (per node log-odds) ◄─────────┘
                                   │
       encoder q(z|ψ̂,b) → z → decoder p(ψ|z,b) → binomial likelihood (abundance)
                              ↘ gate π(z,b)     → Bernoulli presence (sparsity)
                                   │
   generate(batch b): z~prior/VAMP → ψ → inverse transform → ×Bernoulli(π) mask → proportions
```

## Source (`src/`)
- `treevae/` — the model package
  - `tree.py` — tree-ratio utilities: `get_tree_taxa`, `tree_tip_families`,
    `build_synonym_map` (reconcile renamed species to tree tips),
    `load_and_prune_tree`,
    `build_transform_matrices`, `ltn_log_likelihood` (forward),
    `empirical_psi` (encoder feature), `tree_ratio_to_proportions` (inverse),
    `sample_counts` (rel-abundance → counts, memory-safe sequential Binomial)
  - `data.py` — `build_dataset()` + `TreeVAEDataset` (data + tree artifacts)
  - `model.py` — `TreeRatioVAE` (FiLM encoder/decoder + per-taxon hurdle gate, `elbo`, `generate`)
    and `FlatVAE` (tree-free baseline: same machinery, flat softmax/Multinomial head)
- `dataset.py` — `load_and_preprocess()` (stool filter, prevalence filter, covariate encoding)
- `components.py` — shared NN blocks reused by the model (`MLP`, `ConditionalNormalization`=FiLM)

## Experiments (`experiments/`)
- `train_treevae.py` — training entrypoint (reads `configs/treevae/*.json`)
- `generate_treevae.py` — batch-conditional generation + sanity eval (MMD²/CLR, Bray–Curtis, PCoA)
- `compare_treefree.py` — trains Tree VAE vs the tree-free `FlatVAE` baseline on
  identical data/split/hyperparams and scores generation fidelity side by side
  (MMD², alpha error, Bray–Curtis gap, per-taxon mean/prevalence correlation, C2ST)
- `evaluate_treevae.py` — per-batch alpha/beta diversity EDA, generated vs real; for
  `random_effect` models also a debatched section (debatched-composition + u-latent
  ordination by batch, with batch-silhouette mixing scores) and a batch-effect
  clustering view (PCA + Ward dendrogram of the r_b posterior means → cluster studies)
- `sparsity_analysis.py` — zero-structure fidelity: real vs generated (hurdle gate
  ON/OFF) on zero fraction, per-sample richness, per-taxon prevalence + spectrum

## Two data sources (config-dispatched via `"loader"`)
The model/tree machinery is source-agnostic; both builders return the **same bundle
dict** (`dataset, left_mask, parent_mask, node_order, taxa, b_n, n_batches, K,
n_nodes, metadata`).  `treevae.loader.load_bundle(cfg, root)` dispatches on the
config's optional `"loader"` key, and every experiment script calls it:
- `"cmd"` (default) — curatedMetagenomicData via `data.build_dataset` (MetaPhlAn3
  species tree, `configs/treevae/default.json`).
- `"hmc"` — Human Microbiome Compendium via `hmc.build_hmc_dataset`
  (`configs/treevae/hmc.json`); by default it reuses the same MetaPhlAn3 tree as
  `"cmd"`, pruned to genus level (`tree_mode`).

## Data & assets
- `curatedMetagenomicData_output/` — raw tables (`relative_abundance.parquet`,
  `sample_metadata.parquet`, `taxonomy.parquet`). **Do not delete.**
- `assets/metaphlan3_tree.nwk` — MetaPhlAn3 species tree (tip labels `k__…|s__…`)
- **Standard cohort:** N≈18,797 stool samples, **K=130 taxa**, **58 study batches**
  (after dropping studies with <50 participants).
- `hmc_data/` — Human Microbiome Compendium (16S). **Do not delete.** Key files:
  `taxonomic_table.csv.gz` (read counts, genus-level taxa as `kingdom.…​.genus`
  lineage columns, `sample`=`{project}_{srr}`), `sample_metadata.tsv` (batch =
  `project`/BioProject), `projects.csv` (`sample_type` → stool filter).
  HMC is genus-level, so the tree is built one of two ways (`tree_mode`):
  - `"metaphlan"` (**default**) — prune the cMD MetaPhlAn3 species tree to a
    **genus-level** topology over the HMC taxa (`tree.prune_tree_to_genera`,
    matched on genus, one representative tip/genus relabelled to the HMC lineage).
    Only genera present in the tree survive: at stool + prevalence≥0.15, ~115
    prevalent genera → **K≈61** (and samples with no reads in those genera drop).
  - `"taxonomy"` — build the tree straight from the lineage strings
    (`tree.build_taxonomy_tree`, genus taxonomy → unary-collapsed, polytomy-resolved
    binary tree); keeps all ~115 prevalent genera, no Newick needed.
  Either way: ~146k stool samples / ~388 BioProjects (batch = `project`). The loader
  is two-pass and chunked (pass 1 = prevalence, pass 2 = selected columns) to stay
  memory-safe on the 168k×4,680 table; counts are resampled to `count_depth` from
  per-sample proportions (same TaxaPLN convention as the cMD path).

### Sample / taxa selection (data.py `build_dataset`)
0. **Cohort:** stool only; drop studies with **<50 participants** (`min_study_participants=50`,
   counted as unique `subject_id`) — removes 28 small/longitudinal studies (~2,165 samples),
   e.g. BrooksB_2017 (30 participants / 408 samples). No manual study exclusions.
1. **Tree-reachable taxa:** keep only data taxa that appear in the tree, by exact
   match *or* synonym (`build_synonym_map` recovers renames, e.g.
   `Bacteroides vulgatus`→`Phocaeicola vulgatus`, `[Eubacterium] rectale`).
   `build_synonym_map` runs over **all 2,047 abundance columns** (no prevalence
   filter), so renames are recovered globally; 396 tips are synonym-matched.
2. **Then most common:** apply the **15% GLOBAL prevalence** threshold (`min_prevalence`,
   over all retained samples) → K=130. Genuine MAG clusters (`… sp. CAG:…`) stay dropped.

## Common workflows
```bash
PY=/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python   # env with torch/pandas/ete3

# Train (curatedMetagenomicData — default)
$PY experiments/train_treevae.py --config configs/treevae/default.json

# Train on the Human Microbiome Compendium (16S) instead — same model/scripts
$PY experiments/train_treevae.py --config configs/treevae/hmc.json
#   (set "max_samples" in hmc.json to cap N for a quick run)

# Quick smoke run (few epochs on a subset)
$PY experiments/train_treevae.py --config configs/treevae/default.json \
    --epochs 5 --subsample 3000 --out-dir outputs/treevae/smoke

# Per-batch alpha/beta diversity EDA (generated vs real)
$PY experiments/evaluate_treevae.py --run outputs/treevae/default \
    --top-batches 8 --mode vamp
# ...or target a specific set of studies instead of the largest:
$PY experiments/evaluate_treevae.py --run outputs/treevae/default \
    --studies "BrooksB_2017,LoombaR_2017,LiuW_2016,KosticAD_2015,VincentC_2016"

# Exclude studies from BOTH training and eval: set "exclude_studies" in the config,
# e.g. ["ShaoY_2019", "VatanenT_2016"]. Prevalence/K and batch indices are
# recomputed on the retained studies, so train and eval stay consistent.
```

## Model details
- **Tree-ratio transform:** strictly-binary pruned tree → K−1 interior nodes; at each node
  A, θ(A)=σ(ψ(A)) is the left-child count fraction. Likelihood is the binomial NLL summed
  over nodes (`ltn_log_likelihood`); generation inverts it (`tree_ratio_to_proportions`).
- **VAE:** encoder feature is the smoothed empirical log-odds ψ̂; encoder/decoder are
  FiLM-conditioned on batch `b_n` (study). Latent z∈R^L (default 16), Gaussian prior.
- **Two independent conditioning covariates, each with its OWN conditioner:**
  - **batch covariate** `b_n` (from `batch_col`, default `study_name`) — conditioner set
    by **`batch_mode`**:
    - `fixed` (**STANDARD**, `configs/treevae/default.json`) — a learned per-batch FiLM
      embedding conditions encoder + decoder + gate. The encoder reads batch, so the
      latent is **not debatched** and `re_mode="zero"` is a no-op. `kl_re=0`.
      Override with `--batch-mode fixed`.
    - `random_effect` — per-batch latent r_b with variational posterior and prior
      N(0, τ²) (τ learned), driving FiLM in decoder + gate; KL(q(r)‖prior)/N added to
      the ELBO (`kl_re`). The encoder is **batch-free**, so `u` is **debatched** (set
      r_b=0 for batch-corrected reconstructions; evaluate with the debatched section of
      `evaluate_treevae.py`).
  - **label/target covariate** `s_n` (from `label_col`, default `disease`) — conditioner
    set by **`uz_type`** (the MrVI-style u→z module, active only when the covariate has
    >1 level): `film` (default) | `linear` | `mlp` (ResNet-MLP on `[u; label emb]`) |
    `attention` | `xattn1` | `mhattn` (see `components.make_uz`). Override with
    `--uz-type`. These are **independent** of `batch_mode`, so e.g. FiLM for the batch
    effect + MLP for disease = `batch_mode="fixed"`, `uz_type="mlp"`. `uz_type` is saved
    in the checkpoint so eval/inference rebuild the right module.
- **z/u penalty (MrVI-faithful, prevents s_n collapse):** following YosefLab/mrvi
  `_module.py`, the s_n effect `eps = z − z_base` carries a prior `N(0, exp(pz_scale))`,
  and the penalty `kl_z = −log p(eps)` is **added to the ELBO** under the same
  β/kl_warmup as `kl_u`, plus its own `kl_z_weight` multiplier (default `1.0`):
  `loss = recon + β·(kl_u + kl_re) + β·kl_z_weight·kl_z` (see `model.uz_z_and_penalty`
  and `TreeRatioVAE.elbo`). `pz_scale` is **FIXED** by default (`zu_prior_scale=0.0`,
  i.e. std=1; `learn_zu_prior_scale=false`) — this matches mrvi's own default
  (`learn_z_u_prior_scale=False`). **Do not set `learn_zu_prior_scale=true` casually**:
  a *learned* scale lets the optimiser shrink eps and the prior toward 0 *together*
  (as both→0, `−log p(eps)→−∞`, an unbounded free reduction in loss), and the
  eps/prior ratio stays ≈1 throughout — the ratio alone does not detect this joint
  collapse, only the absolute magnitude trending down over many epochs does. (This
  exact failure mode was observed and fixed: with a learned scale, `zu_penalty` and
  `zu_prior` decayed in lockstep 16→11 over 97 epochs with no floor.) Tracked per
  epoch as `zu_penalty` (E[‖eps‖²]) and `zu_prior` (Σexp(2·pz_scale), now a flat
  constant); both appear in `training_curve.png`. Diagnose at convergence with
  `experiments/uz_penalty_plot.py` (per-disease ‖eps‖, disease×disease counterfactual
  distance, and a collapse verdict) — and check that `zu_penalty` has actually
  plateaued, not just that the ratio to `zu_prior` is ≈1.
  - **`zu_penalty` does NOT plateau within the val_loss early-stopping window** —
    `configs/treevae/zu_longrun_diagnostic.json` (patience disabled, 400 epochs,
    `kl_z_weight=1.0`) shows it decaying asymptotically the whole run (16→5.2,
    decelerating but never flat). `default.json` raises `kl_z_weight` to `5.0` to
    pull eps toward equilibrium faster, but this does NOT make the val_loss-best
    checkpoint coincide with a flat `zu_penalty`: `configs/treevae/
    kl_z_weight5_longrun.json` (same weight, patience disabled) shows val_loss
    bottoms out at ep~51 (`zu_penalty`≈10.2, still falling fast) while `zu_penalty`
    only truly flattens by ep~350-400 (≈1.0-1.1) — at the cost of `recon_abund`
    degrading ~7.6% (overfitting val past ep51). **There is no checkpoint that is
    simultaneously at the val_loss minimum and the zu_penalty minimum** — they sit
    at opposite ends of a real reconstruction-vs-eps-convergence tradeoff. Production
    (`outputs/treevae/default`) intentionally keeps val_loss early-stopping (best
    reconstruction; `zu_penalty` still descending at the saved checkpoint) rather
    than training to the late-epoch flat-`zu_penalty` regime.
- **Hurdle gate:** a per-taxon Bernoulli gate π(z, b)=σ(MLP_g(z,b)) (its own FiLM-on-batch
  stack) models presence/absence. Trained with BCE on 1[count>0]; at generation a
  Bernoulli(π) mask zeroes absent taxa before renormalising. This reproduces real
  sparsity — without it generated richness was ~2× too high. Diagnostics split into
  `recon_abund` (tree-ratio) and `recon_pres` (gate) in `training_history.csv`.
- **Objective:** ELBO = (recon_abund + recon_pres) − β·(kl_u + kl_re + kl_z), linear KL warmup; Adam lr=2e-3
  cosine to 0.1×, 85/15 split, early stopping (patience 40).
- **Counts:** relative abundances → Multinomial(depth=100,000) per TaxaPLN.
- **Name reconciliation:** the tree tips use the MetaPhlAn3-version species names while
  the data uses current NCBI names; `build_synonym_map` bridges renames so prevalent
  taxa (incl. the most common, e.g. *P. vulgatus*) aren't lost to nomenclature drift.
  Three stages, each accepting only 1:1 matches: (1) bracket/"Candidatus"-normalised
  full name; (2) globally-unique exact epithet (genus rename); (3) **family-guarded,
  gender-aware** reclassification — recovers renames whose epithet changed Latin
  gender (`Lactobacillus plantarum`→`Lactiplantibacillus plantarum`, `Clostridium
  clostridioforme`→`Enterocloster clostridioformis`) by matching on (gender-stem,
  family) using `tree_tip_families` (from the `f__` lineage) and
  `taxonomy.parquet`'s `family`. The family constraint is essential — a shared
  epithet alone is coincidence (`Staphylococcus aureus` vs `Agromyces aureus`), not
  synonymy — so stage 3 never matches across families. Stage 3 recovers 50 renamed
  species globally; 5 of them clear the 15% stool-prevalence cut and enter the
  model (K 125→130): *P. massiliensis, A. caecimuris, S. odontolytica, E.
  clostridioformis, E. lavalensis*. Strain/SGB variants that would collide with an
  already-matched tip (e.g. `…equolifaciens_1` vs `…equolifaciens`) are left
  unmatched by design — one tip maps to one taxon.

## Notes
- All scripts self-configure `sys.path` (add `src/`).
- **Logging:** every train/inference/eval script calls `treevae.logging_utils.setup_logging`,
  which writes console + a timestamped `logs/<script>_<ts>.log` (and tees `print()`), with an
  env/git/config/args header via `log_context`. `Timer` logs block wall-time.
- `outputs/` and `archive/` are gitignored.
- Tree pruning loads the full 10,430-tip tree; the first `build_dataset` call takes ~30s.

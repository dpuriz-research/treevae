# cmd_eda

A local [Streamlit](https://streamlit.io) app for exploratory analysis of the two
microbiome data sources used by this project, plus the trees and training/eval
artifacts produced by `experiments/`.

## Run locally

```bash
pip install -r dashboard/requirements.txt          # one-time
./dashboard/run_dashboard.sh                        # → http://localhost:8501
# or:  streamlit run dashboard/app.py
```

`PY=/path/to/python ./dashboard/run_dashboard.sh` to pick an interpreter,
`PORT=8600 ./dashboard/run_dashboard.sh` to change the port.

### Public-safe build (for sharing without exposing trained checkpoints)

`./dashboard/run_dashboard_model_free.sh` runs the identical data-exploration
features (Data EDA, Trees, Alpha/Beta diversity, Sparsity, C2ST on real data) with
every trained-model feature removed: no "Real vs models" tabs, and the
Latent/Training curves/Evaluation plots/Run control pages don't exist in the
sidebar at all. It sets `DASHBOARD_MODEL_FREE=1`, which (a) hides those UI
elements in `app.py` and (b) makes `lib/paths.py` point `OUTPUTS_DIR` at a path
that never exists, so checkpoints/training curves/eval images are unreadable at
the filesystem level too — not just hidden. Same flags as the regular script
(`PY=`, `PORT=`), plus `HOST=0.0.0.0` if you need it reachable beyond localhost.

The cloud/default app is public-safe: `DASHBOARD_MODEL_FREE` and
`DASHBOARD_CMD_ONLY` default to public-safe + cMD-only when unset. The private
launcher (`./dashboard/run_dashboard.sh`) explicitly sets both to `0`, exposing
model overlays, run control, and HMC on a trusted machine with local data.

Open the printed URL in a browser. Every page lives behind the **radio list in the
left sidebar** — click a section name to switch pages; the page body re-renders but
the sidebar stays put. Most controls (selectboxes, sliders, filters) take effect
immediately on change; there's no separate "apply" step except where a page has an
explicit **🚀 Launch** button (training / eval reruns), which start a background job
instead of blocking the page.

## How to use each page

**Data EDA** — Start here. Pick a data source (cMD or HMC) at the top; the
**Filters** expander (metadata column + value picker, plus a disease one-hot
multiselect) restricts every plot below it on the page — sample/taxa/batch counts,
metadata category bars, per-taxon prevalence & mean abundance, and the quantitative
variables section (age, BMI, sequencing depth, …: summary stats, distribution,
split-by-category, scatter vs alpha diversity). Leave the filter on "(none)" to see
the full cohort.

**Trees** — Pick a data source to render its tree (MetaPhlAn3 species tree pruned to
prevalent cMD stool taxa, or the HMC genus taxonomy tree) as an interactive Plotly
cladogram. No filters; this is structural, not sample-level.

**Alpha diversity** — Two tabs. *Real data*: pick a metric (richness / Shannon /
Simpson / Pielou) and optionally group by any categorical column. *Real vs models*:
pick a cohort (data source × taxa count), then one or more trained checkpoints to
overlay — the dashboard generates batch-conditional samples on the fly (cached after
the first run) and reports a KS-test table against real. The model picker shows each
checkpoint's training timestamp (`name [model type] · trained YYYY-MM-DD HH:MM`) so
you can tell which run is which.

**Beta diversity** — PCoA with a distance selector (Bray-Curtis / Euclidean /
Aitchison). *Real ordination*: filter by metadata/disease, colour or highlight a
group, view batches combined or as separate panels. *Real vs models*: same model
picker as Alpha diversity (with training timestamps), ordinates pooled real +
generated samples per model side by side with the within-real ↔ real–gen distance
gap. Both tabs cap sample count for the O(N²) distance computation — raise the cap
slider for a more complete (slower) picture.

**Sparsity** — Zero-structure fidelity (how well a model reproduces real
presence/absence patterns, not just abundance). *Real data*: per-sample zero
fraction and richness (optionally grouped), plus the per-taxon prevalence spectrum,
under the same Filters pattern as Data EDA. *Real vs models*: same model picker;
toggle "Apply hurdle gate" to see how much of the zero-structure fidelity comes from
the gate vs the decoder alone, then compare per-taxon detection rate, prevalence
spectra, and per-sample richness against real.

**Training curves** — Discovers every `training_history.csv` under `outputs/`. The
run picker shows each run's training timestamp; pick ≥2 to overlay any shared metric
(e.g. `train_loss`, `val_loss`, `recon_abund`, `zu_penalty`) with a log-scale toggle
and a final-epoch table.

**Evaluation plots** — Browse eval PNGs under `outputs/`. The top selectbox groups
reruns by eval name and shows **the latest timestamp for each** directly in the
dropdown label; pick a group, then a specific timestamped version underneath (newest
first) to see that version's images, with a filename filter and CSV preview. Reruns
land in `<run>/<eval_name>_<timestamp>/` (see `experiments/rerun_evals.py`).

**Run control** — Three tabs, each launching a detached background job (safe to
navigate away; status persists across dashboard reruns):
- *Train a model*: pick a base config from `configs/treevae/`, override covariates
  (`batch_col`/`label_col`, including unconditional `s_n`), model type, `batch_mode`,
  `uz_type`, `kl_z_weight`, z/u prior, epoch count, an optional subsample cap (for a
  smoke test), and the output directory. Review the derived config in the expander,
  then **🚀 Launch training**.
- *Rerun evals*: pick an existing run (by name — these are the same names you'll see
  elsewhere with their training timestamps), choose which evals to (re)run, set the
  cap/top-batches, and **🚀 Launch eval rerun**. Output lands in a fresh timestamped
  folder, which is exactly what the Evaluation plots page's version picker shows.
- *Jobs*: live status table for every job launched from this page (running / done /
  failed), with a log tail per job. Refresh manually or clear finished jobs.

**Model overlays + Run control need torch.** The Alpha/Beta/Sparsity "Real vs
models" tabs and Run control import `torch` + the model package and read the
`outputs/` checkpoints. They are **gracefully hidden** if torch isn't installed, so
the rest of the EDA still runs on the lightweight dependency set.

**Multi-disease handling:** the cMD `disease` column holds semicolon-separated
combos (`CAD;T2D`, `ascites;cirrhosis;hepatitis`). `io.multilabel_onehot` splits
these so a sample contributes to *every* disease it carries — used by the
filter/colour controls and by the EDA "split multi-label" toggle on the disease bar.

## Data it reads (not committed to git — see top-level `.gitignore`)

- `curatedMetagenomicData_output/` — `relative_abundance.parquet`, `sample_metadata.parquet`
- `hmc_data/` — `taxonomic_table.csv.gz`, `sample_metadata.tsv`, `projects.csv`
- `assets/metaphlan3_tree.nwk` — MetaPhlAn3 species tree (committed; 1.5 MB)
- `outputs/` — training runs + evaluation plots (gitignored)

These directories must be present on the machine running the dashboard. They are
large (HMC ≈ 700 MB) so they are **not** in the repo; copy them alongside the code
or point the loaders at your own copies.

## Notes

- All heavy reads are cached (`st.cache_data` / `st.cache_resource`); the first cMD
  tree build prunes the 10,430-tip MetaPhlAn3 tree and takes ~30 s, then is cached.
- HMC's 168k × 4,680 table is read in chunks and subsampled to the chosen cap.
- Code is split into `dashboard/lib/` (`io`, `diversity`, `trees`, `runs`, `models`,
  `jobs`) so each piece is unit-testable without the Streamlit runtime.
- **Model overlays / Run control** (`lib/models.py`, `lib/jobs.py`) are torch-only and
  lazy-imported; they read `outputs/*/best_model.pt`. The first overlay builds the
  data+tree bundle from a checkpoint (~30 s, then cached as a resource). Run-control
  jobs run detached (logs under `outputs/.dashboard_jobs/`) so they survive reruns.

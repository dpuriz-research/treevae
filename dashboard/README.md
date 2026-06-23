# TreeRatioVAE EDA Dashboard

A local [Streamlit](https://streamlit.io) app for exploratory analysis of the two
microbiome data sources used by this project, plus the trees and training/eval
artifacts produced by `experiments/`.

## Sections

| Section | What it does |
|---|---|
| **Data EDA** | Pick cMD or HMC. Sample/taxa/batch counts, metadata category bars, per-taxon prevalence & mean abundance, alpha diversity (richness / Shannon / Simpson / Pielou), groupable by any categorical column. |
| **Trees** | The MetaPhlAn3 species tree pruned to the prevalent cMD stool taxa, or the HMC genus taxonomy tree — rendered as an interactive Plotly cladogram. |
| **Training curves** | Discovers every `training_history.csv` under `outputs/`. Overlay any metric across runs, log-scale toggle, final-epoch table. |
| **Evaluation plots** | Browses every folder of PNGs under `outputs/` (e.g. per-disease / per-batch panels), with a filename filter (= "view by batch") and CSV preview. |
| **PCoA (Bray-Curtis)** | Ordination by batch — *combined* (one plot) or *separate* (one panel per batch). Filter by **any metadata column** (disease, antibiotic use, country, …) and by **disease one-hot** (OR over individual diseases). Colour by a column or highlight a single disease (has/no). Subsample-capped because Bray-Curtis is O(N²). |

**Multi-disease handling:** the cMD `disease` column holds semicolon-separated
combos (`CAD;T2D`, `ascites;cirrhosis;hepatitis`). `io.multilabel_onehot` splits
these so a sample contributes to *every* disease it carries — used by the PCoA
disease filter/colour and by the EDA "split multi-label" toggle on the disease bar.

## Run locally

```bash
pip install -r dashboard/requirements.txt          # one-time
./dashboard/run_dashboard.sh                        # → http://localhost:8501
# or:  streamlit run dashboard/app.py
```

`PY=/path/to/python ./dashboard/run_dashboard.sh` to pick an interpreter,
`PORT=8600 ./dashboard/run_dashboard.sh` to change the port.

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
- Code is split into `dashboard/lib/` (`io`, `diversity`, `trees`, `runs`) so each
  piece is unit-testable without the Streamlit runtime.

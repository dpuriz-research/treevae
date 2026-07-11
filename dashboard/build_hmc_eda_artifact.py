"""Build a small, committable HMC EDA artifact so the PUBLIC/cloud dashboard
(where the 739M raw hmc_data/ is gitignored) can still serve the model-free
Data-EDA / Alpha / Beta / Sparsity pages for HMC.

Run locally (where hmc_data/ is present):
    python dashboard/build_hmc_eda_artifact.py
Writes assets/hmc_eda/{props.parquet, meta.parquet, meta.json} (~few MB). These
ARE committed (unlike hmc_data/); io.get_hmc_dataset falls back to them when the
raw table is absent. Rebuild if the cohort definition changes.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dashboard"))
import lib.io as io  # noqa: E402

MAX_SAMPLES = 20000     # representative subsample committed for the cloud
MIN_PREV = 0.15         # floor prevalence (sliders can only go higher at load time)
OUT = ROOT / "assets" / "hmc_eda"
OUT.mkdir(parents=True, exist_ok=True)

ds = io.get_hmc_dataset(max_samples=MAX_SAMPLES, min_prevalence=MIN_PREV,
                        stool_only=True, seed=42)
props, meta = ds["props"], ds["meta"]
props.to_parquet(OUT / "props.parquet")
meta.to_parquet(OUT / "meta.parquet")
(OUT / "meta.json").write_text(json.dumps({
    "batch_col": ds["batch_col"], "disease_col": ds["disease_col"],
    "cat_cols": ds["cat_cols"], "num_cols": ds["num_cols"],
    "taxa": ds["taxa"], "name": ds["name"],
    "n_total_stool": int(ds["n_total_stool"]),
    "min_prevalence_floor": MIN_PREV, "n_samples": int(len(props)),
}, indent=2))
print(f"wrote {OUT}: props {props.shape}, meta {meta.shape}, "
      f"n_total_stool={ds['n_total_stool']:,}")

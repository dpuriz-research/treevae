"""Load disease_nonnewborn (cmd) and hmc_qc (hmc) bundles and cache EDA arrays
to docs/deck_assets/, for plot_eda.py / build_thesis_presentation.py.
Run once; slow (HMC two-pass load, ~1-2 min). Do NOT touch
curatedMetagenomicData_output/ or hmc_data/ (read-only).
"""
import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "docs" / "deck_assets"
OUT.mkdir(exist_ok=True)

import pandas as pd
from treevae.loader import load_bundle

def dump_cmd():
    cfg = json.load(open(ROOT / "configs/treevae/zoo/disease_nonnewborn_zoo_vae_dtm_nogate.json"))
    bundle = load_bundle(cfg, ROOT)
    meta = bundle["metadata"]
    print("disease_nonnewborn metadata cols:", list(meta.columns))
    print("N =", len(meta), "K =", bundle["K"], "n_batches =", bundle["n_batches"])
    meta.to_parquet(OUT / "disease_nonnewborn_meta.parquet")

def dump_hmc():
    cfg = json.load(open(ROOT / "configs/treevae/zoo/hmc_qc_zoo_vae_dtm_nogate.json"))
    bundle = load_bundle(cfg, ROOT)
    meta = bundle["metadata"]
    print("hmc_qc metadata cols:", list(meta.columns))
    print("N =", len(meta), "K =", bundle["K"], "n_batches =", bundle["n_batches"])
    meta.to_parquet(OUT / "hmc_qc_meta.parquet")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("cmd", "both"):
        dump_cmd()
    if which in ("hmc", "both"):
        dump_hmc()

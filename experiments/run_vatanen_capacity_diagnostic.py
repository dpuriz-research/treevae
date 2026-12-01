#!/usr/bin/env python
"""Targeted Vatanen LTN capacity diagnostic.

Runs a common 80-epoch Vatanen fit, a reconstruction-only upper-bound fit, and
one-at-a-time capacity increases. It reports posterior predictive, topology-
aware diagnostics rather than relying on ELBO alone.

The project currently has several retired optional model modules absent while
treevae.loader still imports their symbols. This runner supplies private
in-process stubs only for those unused model families. The active tree LTN path
is unchanged; no project source is patched or shadowed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
BASE_RUN = ROOT / "outputs/playground/vatanen2016_tree_ltn_all_batches"
DTM_RUN = ROOT / "outputs/playground/vatanen2016_dtm_all_batches"
OUT_ROOT = ROOT / "outputs/playground/vatanen_capacity_diagnostic"


def install_unused_optional_model_stubs() -> None:
    """Make loader importable after optional-model pruning.

    None of these classes/functions are invoked by this diagnostic: every
    trained arm is model="tree". Raising on construction guards against
    accidentally using an unrelated model family through this compatibility
    shim.
    """
    modules = {
        "treevae.treeln": ("TreeLN",),
        "treevae.ltnmn": ("LTNMultinomial",),
        "treevae.ltnpaper": ("PaperLTN",),
        "treevae.dm_paper": ("PaperDTM", "PaperDM"),
        "treevae.ltn_pg": ("LTNPolyaGamma", "LNPolyaGamma"),
        "treevae.dm_gibbs": ("DTMGibbs", "DMGibbs"),
        "treevae.cfm": ("CFM",),
        "treevae.plntree": ("TaxaPLN", "TaxaPLNZI"),
        "treevae.gibbs_common": ("build_stick_breaking_masks", "build_random_balanced_masks"),
    }

    def unavailable(symbol: str):
        def _raise(*_args, **_kwargs):
            raise RuntimeError(
                f"{symbol} is a retired optional model and is unavailable in "
                "the current source checkout.")
        return _raise

    for module_name, names in modules.items():
        if module_name in sys.modules:
            continue
        module = types.ModuleType(module_name)
        for name in names:
            setattr(module, name, type(name, (), {"__init__": unavailable(name)})
                    if name[:1].isupper() else unavailable(name))
        sys.modules[module_name] = module


def temporary_sitecustomize() -> tempfile.TemporaryDirectory:
    """A subprocess equivalent of install_unused_optional_model_stubs."""
    tmp = tempfile.TemporaryDirectory(prefix="treevae_optional_stubs_")
    code = """
import sys, types
modules = {
    "treevae.treeln": ("TreeLN",),
    "treevae.ltnmn": ("LTNMultinomial",),
    "treevae.ltnpaper": ("PaperLTN",),
    "treevae.dm_paper": ("PaperDTM", "PaperDM"),
    "treevae.ltn_pg": ("LTNPolyaGamma", "LNPolyaGamma"),
    "treevae.dm_gibbs": ("DTMGibbs", "DMGibbs"),
    "treevae.cfm": ("CFM",),
    "treevae.plntree": ("TaxaPLN", "TaxaPLNZI"),
    "treevae.gibbs_common": ("build_stick_breaking_masks", "build_random_balanced_masks"),
}
def unavailable(symbol):
    def _raise(*args, **kwargs):
        raise RuntimeError(f"{symbol} is unavailable in this pruned checkout.")
    return _raise
for module_name, names in modules.items():
    if module_name not in sys.modules:
        module = types.ModuleType(module_name)
        for name in names:
            setattr(module, name, type(name, (), {"__init__": unavailable(name)})
                    if name[:1].isupper() else unavailable(name))
        sys.modules[module_name] = module
"""
    (Path(tmp.name) / "sitecustomize.py").write_text(code)
    return tmp


def posterior_leaf_draws(model, counts, batches, n_draws: int):
    """Posterior leaf proportions, including the LTN conditional split noise."""
    from treevae.notebook_diagnostics import _posterior_theta_draws
    from treevae.tree import tree_ratio_to_proportions

    theta, _ = _posterior_theta_draws(model, counts, batches, n_draws)
    psi = torch.logit(theta.clamp(1e-6, 1 - 1e-6))
    n_draws, n_samples, _ = psi.shape
    p = tree_ratio_to_proportions(
        psi.reshape(n_draws * n_samples, -1), model.left_mask, model.parent_mask)
    return p.reshape(n_draws, n_samples, -1)


def score_run(name: str, run_dir: Path, n_draws: int, seed: int) -> dict:
    from scipy.spatial.distance import braycurtis
    from treevae.notebook_diagnostics import load_fitted_run

    torch.manual_seed(seed)
    checkpoint, bundle, model, device = load_fitted_run(run_dir, ROOT, device=torch.device("cpu"))
    counts = bundle["dataset"].counts.to(device)
    batches = bundle["b_n"].to(device)
    observed_counts = counts.cpu().numpy().astype(float)
    depth = observed_counts.sum(axis=1)
    observed_p = observed_counts / depth[:, None]
    observed_richness = (observed_counts > 0).sum(axis=1)
    p_draws = posterior_leaf_draws(model, counts, batches, n_draws).cpu().numpy()
    fit_p = p_draws.mean(axis=0)
    expected_richness = (
        1 - np.power(np.clip(1 - p_draws, 0, 1), depth[None, :, None])
    ).sum(axis=-1).mean(axis=0)
    parent = model.parent_mask.cpu().numpy()
    nonroot = parent.sum(axis=1) < parent.shape[1]
    observed_clade = observed_p @ parent.T
    fitted_clade = fit_p @ parent.T
    clade_mae = np.abs(observed_clade - fitted_clade)[:, nonroot].mean(axis=1)
    bray = np.asarray([braycurtis(x, y) for x, y in zip(observed_p, fit_p)])

    history_path = run_dir / "training_history.csv"
    history = pd.read_csv(history_path) if history_path.exists() else None
    best = history.loc[history.val_loss.idxmin()] if history is not None else None
    config = checkpoint["config"]
    return {
        "arm": name,
        "run_dir": str(run_dir),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "latent_dim": int(config["latent_dim"]),
        "hidden": int(config["hidden"]),
        "n_layers": int(config["n_layers"]),
        "psi_noise_rank": int(config.get("psi_noise_rank", 0)),
        "beta": float(config.get("beta", 1.0)),
        "mean_posterior_clade_mae": float(clade_mae.mean()),
        "median_posterior_clade_mae": float(np.median(clade_mae)),
        "mean_posterior_bray": float(bray.mean()),
        "mean_observed_richness": float(observed_richness.mean()),
        "mean_expected_richness": float(expected_richness.mean()),
        "mean_expected_minus_observed_richness": float(
            (expected_richness - observed_richness).mean()),
        "mean_absolute_richness_error": float(
            np.abs(expected_richness - observed_richness).mean()),
        "best_epoch": int(best.epoch) if best is not None else np.nan,
        "best_val_loss": float(best.val_loss) if best is not None else np.nan,
        "best_val_recon": float(best.val_recon) if best is not None else np.nan,
        "best_val_kl_u": float(best.val_kl) if best is not None else np.nan,
        "best_val_kl_psi": float(best.val_kl_eps) if best is not None else np.nan,
    }


def make_arms(base: dict, epochs: int) -> dict[str, dict]:
    common = dict(base)
    common.update(
        epochs=epochs, patience=epochs, beta=1.0, beta_schedule="linear",
        kl_warmup=20, zero_inflated=False, psi_explicit_effects=True,
        psi_hetero=True, psi_cov="lowrank", seed=42,
    )
    return {
        "baseline": dict(common),
        "recon_only_beta0": dict(common, beta=0.0, beta_schedule="constant", kl_warmup=1),
        "latent16": dict(common, latent_dim=16),
        "hidden128": dict(common, hidden=128),
        "depth2": dict(common, n_layers=2),
        "rank9_full_node_noise": dict(common, psi_noise_rank=9),
        "joint_large": dict(common, latent_dim=16, hidden=128, n_layers=2,
                            psi_noise_rank=9),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--posterior-draws", type=int, default=128)
    parser.add_argument("--force", action="store_true",
                        help="retrain completed arms rather than reusing checkpoints")
    args = parser.parse_args()

    if not (BASE_RUN / "best_model.pt").exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {BASE_RUN}")
    install_unused_optional_model_stubs()
    sys.path.insert(0, str(SRC))

    base = json.loads((BASE_RUN / "notebook_config.json").read_text())
    arms = make_arms(base, args.epochs)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    with temporary_sitecustomize() as tmp:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([tmp, str(SRC), env.get("PYTHONPATH", "")])
        for name, config in arms.items():
            out_dir = OUT_ROOT / name
            out_dir.mkdir(parents=True, exist_ok=True)
            config = dict(config, out_dir=str(out_dir))
            config_path = out_dir / "config.json"
            config_path.write_text(json.dumps(config, indent=2) + "\n")
            if args.force or not (out_dir / "best_model.pt").exists():
                with (out_dir / "train.log").open("w") as log:
                    subprocess.run(
                        [sys.executable, "experiments/train_treevae.py", "--config", str(config_path)],
                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            rows.append(score_run(name, out_dir, args.posterior_draws, seed=42))

    if (DTM_RUN / "best_model.pt").exists():
        rows.append(score_run("DTM_reference", DTM_RUN, args.posterior_draws, seed=42))
    summary = pd.DataFrame(rows).sort_values("mean_posterior_clade_mae")
    summary.to_csv(OUT_ROOT / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nWrote {OUT_ROOT / 'summary.csv'}")


if __name__ == "__main__":
    main()

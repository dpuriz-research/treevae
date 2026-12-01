#!/usr/bin/env python
"""Compare conditional (within-batch) covariance recovery for fitted LTN/DTM runs.

This deliberately scores CLR covariance/correlation of *compositions*, rather
than count covariance.  That avoids awarding a model for merely matching the
fixed-depth Multinomial noise.  It reports two distinct views:

* posterior: one sample from q(u, psi | x) for each observed sample.  This asks
  whether the fitted posterior can reproduce observed covariance.
* prior: unconditional u draws, decoded conditional on the observed batch.  This
  asks whether the fitted generative model reproduces covariance without access
  to x.  For LTN, this uses p(eps | z), not the encoder-only q(eps | x).

The active codebase's conjugate comparator is TreeDMVAE (DTM).  The retired
tree-free FlatDMVAE is intentionally not loaded here: an archived checkpoint
would not be a matched or reproducible comparison against current runs.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae.notebook_diagnostics import _posterior_theta_draws, load_fitted_run
from treevae.tree import empirical_psi, tree_ratio_to_proportions


def clr_from_counts(counts: np.ndarray, pseudo: float = 0.5) -> np.ndarray:
    """CLR with the same finite pseudocount for observed and generated samples."""
    x = np.asarray(counts, dtype=float) + pseudo
    log_x = np.log(x)
    return log_x - log_x.mean(axis=1, keepdims=True)


def clr_from_props(props: np.ndarray, depth: int, pseudo: float = 0.5) -> np.ndarray:
    """CLR on latent compositions expressed at the common model depth."""
    return clr_from_counts(np.asarray(props, dtype=float) * float(depth), pseudo)


def residualize_by_batch(values: np.ndarray, batches: np.ndarray) -> np.ndarray:
    """Remove each batch mean before pooling conditional covariance."""
    result = np.empty_like(values)
    for batch in np.unique(batches):
        mask = batches == batch
        result[mask] = values[mask] - values[mask].mean(axis=0, keepdims=True)
    return result


def split_logits_from_props(props: np.ndarray, left_mask: torch.Tensor,
                            parent_mask: torch.Tensor, depth: int) -> np.ndarray:
    """Tree logits at the observed count resolution, with the same .5 smoothing.

    A raw Beta draw can be arbitrarily near zero, whereas a depth-500 observed
    sample cannot distinguish probabilities below roughly 1/500.  Applying
    ``empirical_psi`` to expected counts gives generated and observed matrices
    the same finite-resolution transform instead of spuriously punishing DTM's
    valid extreme Beta tails.
    """
    expected_counts = torch.as_tensor(np.asarray(props) * float(depth), dtype=torch.float32)
    return empirical_psi(expected_counts, left_mask.cpu(), parent_mask.cpu()).numpy()


def matrix_metrics(real_clr: np.ndarray, generated_clr: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    # A taxon/split can be constant in a small individual batch.  Correlation is
    # undefined there, so score only dimensions variable in both real and model
    # rather than turning the whole batch into NaNs.
    keep = ((np.var(real_clr, axis=0) > 1e-12) &
            (np.var(generated_clr, axis=0) > 1e-12))
    real_clr, generated_clr = real_clr[:, keep], generated_clr[:, keep]
    if real_clr.shape[1] < 2:
        nan_matrix = np.full((2, 2), np.nan)
        return ({"correlation_frobenius": np.nan, "correlation_offdiag_mae": np.nan,
                 "correlation_offdiag_r": np.nan, "covariance_relative_frobenius": np.nan,
                 "covariance_offdiag_r": np.nan, "median_variance_ratio": np.nan},
                nan_matrix, nan_matrix)
    real_cov = np.cov(real_clr, rowvar=False, ddof=1)
    generated_cov = np.cov(generated_clr, rowvar=False, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        real_corr = np.corrcoef(real_clr, rowvar=False)
        generated_corr = np.corrcoef(generated_clr, rowvar=False)
    offdiag = ~np.eye(real_cov.shape[0], dtype=bool)
    corr_difference = real_corr - generated_corr
    cov_difference = real_cov - generated_cov
    real_offdiag = real_corr[offdiag]
    generated_offdiag = generated_corr[offdiag]
    cov_real_offdiag = real_cov[offdiag]
    cov_generated_offdiag = generated_cov[offdiag]
    def safe_r(a: np.ndarray, b: np.ndarray) -> float:
        if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
            return np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(np.corrcoef(a, b)[0, 1])

    return {
        "correlation_frobenius": float(np.linalg.norm(corr_difference, "fro")),
        "correlation_offdiag_mae": float(np.abs(corr_difference[offdiag]).mean()),
        "correlation_offdiag_r": safe_r(real_offdiag, generated_offdiag),
        "covariance_relative_frobenius": float(np.linalg.norm(cov_difference, "fro") /
                                               np.linalg.norm(real_cov, "fro")),
        "covariance_offdiag_r": safe_r(cov_real_offdiag, cov_generated_offdiag),
        "median_variance_ratio": float(np.median(np.diag(generated_cov)) /
                                         np.median(np.diag(real_cov))),
    }, real_corr, generated_corr


def balanced_indices(batches: np.ndarray, n_per_batch: int, seed: int,
                     max_batches: int | None) -> tuple[np.ndarray, np.ndarray]:
    levels, sizes = np.unique(batches, return_counts=True)
    order = np.argsort(sizes)[::-1]
    levels = levels[order]
    if max_batches is not None:
        levels = levels[:max_batches]
    rng = np.random.default_rng(seed)
    selected = []
    for batch in levels:
        candidates = np.flatnonzero(batches == batch)
        selected.append(rng.choice(candidates, min(n_per_batch, len(candidates)), replace=False))
    return np.concatenate(selected), levels


@torch.no_grad()
def posterior_props(model, counts: torch.Tensor, batches: torch.Tensor, device: torch.device,
                    chunk_size: int, seed: int) -> np.ndarray:
    """One consistent q draw per actual sample, converted to leaf proportions."""
    result = []
    for start in range(0, len(counts), chunk_size):
        stop = min(start + chunk_size, len(counts))
        torch.manual_seed(seed + start)
        theta, _ = _posterior_theta_draws(model, counts[start:stop].to(device),
                                          batches[start:stop].to(device), n_draws=1)
        psi = torch.logit(theta[0].clamp(1e-6, 1.0 - 1e-6))
        result.append(tree_ratio_to_proportions(
            psi, model.left_mask, model.parent_mask).cpu().numpy())
    return np.vstack(result)


@torch.no_grad()
def prior_props(model, batch_ids: np.ndarray, device: torch.device, seed: int) -> np.ndarray:
    """Generate exactly one independent prior composition per selected real row."""
    torch.manual_seed(seed)
    result = np.empty((len(batch_ids), model.K), dtype=np.float32)
    for batch in np.unique(batch_ids):
        take = batch_ids == batch
        n = int(take.sum())
        props = model.generate(int(batch), n, mode="prior", apply_gate=True)
        result[take] = props.cpu().numpy()
    return result


def paired_batch_metrics(real_clr: np.ndarray, generated_clr: np.ndarray, batches: np.ndarray,
                         labels: dict[int, str], model: str, source: str) -> list[dict]:
    rows = []
    for batch in np.unique(batches):
        take = batches == batch
        metrics, _, _ = matrix_metrics(real_clr[take], generated_clr[take])
        rows.append({"model": model, "source": source, "batch_idx": int(batch),
                     "batch": str(labels.get(int(batch), f"batch{batch}")), "n": int(take.sum()),
                     **metrics})
    return rows


def _offdiag_scatter(ax, real_corr: np.ndarray, generated_corr: np.ndarray, title: str,
                     color: str, space_label: str) -> None:
    offdiag = ~np.eye(real_corr.shape[0], dtype=bool)
    x, y = real_corr[offdiag], generated_corr[offdiag]
    ax.scatter(x, y, s=5, alpha=.22, color=color, linewidths=0)
    limit = max(.25, float(np.abs(np.r_[x, y]).max()))
    ax.plot([-limit, limit], [-limit, limit], "k--", lw=1)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), title=title,
           xlabel=f"Observed conditional {space_label} correlation",
           ylabel=f"Generated {space_label} correlation")
    ax.grid(alpha=.18)


def make_figures(global_rows: pd.DataFrame, matrices: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
                 per_batch: pd.DataFrame, out_dir: Path, cohort: str, *, space_label: str,
                 filename_prefix: str) -> tuple[Path, Path]:
    colors = {"LTN": "#2874ae", "DTM": "#e6862f"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    for row, source in enumerate(("posterior", "prior")):
        for col, model in enumerate(("LTN", "DTM")):
            real_corr, generated_corr = matrices[(source, model)]
            info = global_rows[(global_rows.source == source) & (global_rows.model == model)].iloc[0]
            _offdiag_scatter(
                axes[row, col], real_corr, generated_corr,
                f"{source.title()} — {model}\noff-diagonal r={info.correlation_offdiag_r:.3f}; "
                f"relative cov. error={info.covariance_relative_frobenius:.2f}", colors[model], space_label)
    fig.suptitle(f"{cohort}: conditional {space_label} covariance recovery", y=.995, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .965))
    scatter_path = out_dir / f"{filename_prefix}_offdiagonal_scatter.png"
    fig.savefig(scatter_path, dpi=170, bbox_inches="tight")
    plt.close(fig)

    metrics = (("correlation_offdiag_r", "Off-diagonal correlation r (higher)"),
               ("covariance_relative_frobenius", "Relative covariance error (lower)"),
               ("median_variance_ratio", "Median CLR variance ratio (target 1)"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (metric, label) in zip(axes, metrics):
        x_positions, x_labels = [], []
        for source_id, source in enumerate(("posterior", "prior")):
            for model_id, model in enumerate(("LTN", "DTM")):
                values = per_batch[(per_batch.source == source) & (per_batch.model == model)][metric].dropna().values
                position = source_id * 3 + model_id
                bp = ax.boxplot(values, positions=[position], widths=.64, showfliers=False, patch_artist=True)
                bp["boxes"][0].set(facecolor=colors[model], alpha=.64)
                jitter = np.random.default_rng(42 + position).normal(position, .06, len(values))
                ax.scatter(jitter, values, s=13, alpha=.38, color=colors[model], linewidths=0)
                x_positions.append(position); x_labels.append(f"{source}\n{model}")
        ax.set(xticks=x_positions, xticklabels=x_labels, title=label)
        ax.grid(axis="y", alpha=.2)
    axes[0].axhline(0, color="black", ls="--", lw=1)
    axes[2].axhline(1, color="black", ls="--", lw=1)
    fig.suptitle(f"{cohort}: {space_label} covariance recovery across batches", y=1.02, fontsize=14)
    fig.tight_layout()
    summary_path = out_dir / f"{filename_prefix}_by_batch_summary.png"
    fig.savefig(summary_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return scatter_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ltn-run", required=True, type=Path)
    parser.add_argument("--dtm-run", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--n-per-batch", type=int, default=160)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cohort-label", default="Cohort")
    args = parser.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        _, ltn_bundle, ltn, ltn_device = load_fitted_run(args.ltn_run, ROOT)
        _, dtm_bundle, dtm, dtm_device = load_fitted_run(args.dtm_run, ROOT)
    if not np.array_equal(np.asarray(ltn_bundle["taxa"]), np.asarray(dtm_bundle["taxa"])):
        raise ValueError("LTN and DTM runs use different taxa; covariance comparison would be invalid.")
    if not torch.equal(ltn_bundle["dataset"].counts.cpu(), dtm_bundle["dataset"].counts.cpu()):
        raise ValueError("LTN and DTM runs do not share identically ordered real data.")

    all_batches = ltn_bundle["b_n"].cpu().numpy()
    selected, _ = balanced_indices(all_batches, args.n_per_batch, args.seed, args.max_batches)
    selected_batches = all_batches[selected]
    counts = ltn_bundle["dataset"].counts[selected]
    batch_tensor = ltn_bundle["b_n"][selected]
    real_clr = clr_from_counts(counts.cpu().numpy())
    real_split_logit = empirical_psi(counts, ltn.left_mask.cpu(), ltn.parent_mask.cpu()).cpu().numpy()
    labels = ltn_bundle["metadata"].groupby("batch_idx")["batch_label"].first().to_dict()
    # count_depth="n_reads" (real per-sample cMD depth) has no single scalar --
    # this `depth` is only a common REFERENCE scale for the CLR pseudocount
    # below, not the model's actual per-sample resampling, so the historical
    # 100,000 is a fine fallback rather than plumbing per-row depths through a
    # display statistic.
    depth = (100_000 if isinstance(ltn.count_depth, str) else int(ltn.count_depth))

    generated = {
        ("posterior", "LTN"): posterior_props(ltn, counts, batch_tensor, ltn_device, args.chunk_size, args.seed + 100),
        ("posterior", "DTM"): posterior_props(dtm, counts, batch_tensor, dtm_device, args.chunk_size, args.seed + 200),
        ("prior", "LTN"): prior_props(ltn, selected_batches, ltn_device, args.seed + 300),
        ("prior", "DTM"): prior_props(dtm, selected_batches, dtm_device, args.seed + 400),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Leaf CLR covariance is the observable taxa-level target.  Split-logit
    # covariance is the LTN paper's native target: its correlated normal noise
    # lives in precisely this tree-node coordinate system.
    real_spaces = {
        "leaf_clr": real_clr,
        "tree_split_logit": real_split_logit,
    }
    global_rows, per_batch_rows, matrices = [], [], {}
    for space, real_values in real_spaces.items():
        real_within = residualize_by_batch(real_values, selected_batches)
        for (source, model), props in generated.items():
            generated_values = (clr_from_props(props, depth) if space == "leaf_clr"
                                else split_logits_from_props(props, ltn.left_mask, ltn.parent_mask, depth))
            generated_within = residualize_by_batch(generated_values, selected_batches)
            metrics, real_corr, generated_corr = matrix_metrics(real_within, generated_within)
            global_rows.append({"model": model, "source": source, "space": space,
                                "scope": "pooled_within_batch", "n_samples": len(selected),
                                "n_batches": len(np.unique(selected_batches)),
                                "n_dimensions": generated_values.shape[1], **metrics})
            matrices[(space, source, model)] = (real_corr, generated_corr)
            rows = paired_batch_metrics(real_values, generated_values, selected_batches,
                                        labels, model, source)
            per_batch_rows.extend({"space": space, **row} for row in rows)

    global_df = pd.DataFrame(global_rows)
    per_batch_df = pd.DataFrame(per_batch_rows)
    global_df.to_csv(args.out_dir / "covariance_global_summary.csv", index=False)
    per_batch_df.to_csv(args.out_dir / "covariance_by_batch.csv", index=False)
    figures = []
    for space, label, prefix in (("leaf_clr", "taxa CLR", "covariance"),
                                 ("tree_split_logit", "tree-split logit", "tree_split_covariance")):
        space_global = global_df[global_df.space == space]
        space_batch = per_batch_df[per_batch_df.space == space]
        space_matrices = {(source, model): matrices[(space, source, model)]
                          for source in ("posterior", "prior") for model in ("LTN", "DTM")}
        figures.extend(make_figures(space_global, space_matrices, space_batch, args.out_dir,
                                    args.cohort_label, space_label=label, filename_prefix=prefix))
    print(global_df.sort_values(["space", "source", "model"]).round(4).to_string(index=False))
    print("wrote " + ", ".join(path.name for path in figures) +
          ", covariance_global_summary.csv, covariance_by_batch.csv")


if __name__ == "__main__":
    main()

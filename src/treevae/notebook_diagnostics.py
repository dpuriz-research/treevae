"""Readable posterior and matched-counterfactual diagnostics for the playground.

The functions deliberately operate on *fitted* models.  They are not training
metrics: posterior predictive calibration asks whether the per-sample posterior
can reproduce observed tree splits, while the counterfactual check asks whether
a source sample decoded in a matched target batch moves towards that target.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import braycurtis

from .dm import TreeDMVAE
from .loader import build_model, load_bundle
from .tree import sample_counts


DEFAULT_MACROREGION = {
    "NLD": "Europe", "GBR": "Europe", "ITA": "Europe", "DEU": "Europe",
    "FRA": "Europe", "ESP": "Europe", "SWE": "Europe", "DNK": "Europe",
    "ISR": "Western Asia", "USA": "North America", "CAN": "North America",
}


def load_fitted_run(run_dir, root, device=None):
    """Return checkpoint, data bundle and evaluation-mode model for one run."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(run_dir) / "best_model.pt", map_location=device,
                            weights_only=False)
    bundle = load_bundle(checkpoint["config"], Path(root))
    model = build_model(checkpoint, bundle, device)
    model.eval()
    return checkpoint, bundle, model, device


def _balanced_indices(batches, n_per_batch, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for batch in np.unique(batches):
        idx = np.flatnonzero(batches == batch)
        chosen.extend(rng.choice(idx, min(len(idx), n_per_batch), replace=False))
    return np.asarray(chosen, dtype=int)


def _node_counts(counts, left_mask, parent_mask):
    return counts @ left_mask.t(), counts @ parent_mask.t()


@torch.no_grad()
def _posterior_theta_draws(model, counts, batches, n_draws):
    """Draw split probabilities from q(u, eps | x), or q(u | x), for DTM.

    For LTN with a node residual this uses q(eps|x), not p(eps|z): that is the
    correct distribution for an *actual-sample posterior* diagnostic.  The
    prior-generation panels elsewhere in the notebook test p(eps|z).
    """
    n = counts.shape[0]
    mu, logvar = model.encode(counts, batches)
    u = (mu.unsqueeze(0) + torch.exp(.5 * logvar).unsqueeze(0)
         * torch.randn(n_draws, n, mu.shape[-1], device=counts.device))
    s_rep = batches.repeat(n_draws)
    z = model._apply_uz(u.reshape(n_draws * n, -1), s_rep)

    if isinstance(model, TreeDMVAE):
        a, b, _ = model.decode(z, s_rep)
        theta = torch.distributions.Beta(a, b).sample()
        theta = theta.reshape(n_draws, n, -1)
        extra = {"median_q_eps_sd": np.nan, "median_p_eps_sd": np.nan}
    else:
        if getattr(model, "psi_dist", "legacy") != "legacy":
            # This branch hardcodes theta = sigmoid(psi + eps), the "legacy"
            # psi_dist combination rule. Under psi_dist="dirichlet" a plain
            # TreeRatioVAE (not TreeDMVAE) also returns (a, b, gate_logits)
            # from decode() -- a 3-tuple that would silently mis-unpack into
            # (psi, _, h_dec) above -- and under "gaussian" psi is only the
            # MEAN of a two-stage draw, not sigmoid+eps's actual theta, so
            # "posterior calibration" would need its own extension of this
            # function's semantics rather than reusing this formula as-is.
            # Neither case has been designed for here; raise clearly instead
            # of silently computing the wrong thing.
            raise NotImplementedError(
                f"_posterior_theta_draws doesn't support psi_dist={model.psi_dist!r} "
                "on a plain TreeRatioVAE yet -- it hardcodes the 'legacy' "
                "theta = sigmoid(psi + eps) combination rule. Extending it needs "
                "its own design for what 'posterior calibration' means under the "
                "two-stage/dirichlet output distributions.")
        psi, _, h_dec = model.decode(z, s_rep, return_hidden=True)
        if model.psi_residual is None:
            eps = torch.zeros_like(psi)
            extra = {"median_q_eps_sd": 0.0, "median_p_eps_sd": 0.0}
        else:
            h_enc = model._enc_hidden(counts, batches)
            eps_mu, eps_logvar = model.psi_residual.posterior(h_enc)
            eps = (eps_mu.repeat(n_draws, 1)
                   + torch.exp(.5 * eps_logvar).repeat(n_draws, 1)
                   * torch.randn_like(psi))
            q_sd = torch.exp(.5 * eps_logvar).median().item()
            if hasattr(model.psi_residual, "prior_params"):
                L, d = model.psi_residual.prior_params(h_dec)
                p_sd = (L.square().sum(-1) + d).sqrt().median().item()
            else:
                p_sd = np.nan
            extra = {"median_q_eps_sd": q_sd, "median_p_eps_sd": p_sd}
        theta = torch.sigmoid(psi + eps).reshape(n_draws, n, -1)

    extra["median_q_u_sd"] = torch.exp(.5 * logvar).median().item()
    return theta, extra


@torch.no_grad()
def posterior_split_diagnostics(run_dir, root, *, n_per_batch=60, n_draws=128,
                                seed=42, model_name=None):
    """Posterior-predictive split calibration, stratified by batch.

    The 90% interval is for observed left-child counts after integrating over
    the sample posterior and the observation model.  Its nominal target is 0.9;
    values far below it flag overconfident/wrong posteriors even when a decoder
    reconstructs posterior means well.
    """
    _, bundle, model, device = load_fitted_run(run_dir, root)
    dataset = bundle["dataset"]
    all_batches = bundle["b_n"].cpu().numpy()
    idx = _balanced_indices(all_batches, n_per_batch, seed)
    counts = dataset.counts[idx].to(device)
    batches = torch.as_tensor(all_batches[idx], device=device, dtype=torch.long)
    theta, latent = _posterior_theta_draws(model, counts, batches, n_draws)
    left, parent = _node_counts(counts, model.left_mask, model.parent_mask)
    active = parent > 0
    draws = torch.distributions.Binomial(
        total_count=parent.unsqueeze(0).expand_as(theta), probs=theta).sample()
    low, high = torch.quantile(draws, torch.tensor([.05, .95], device=device), dim=0)
    expected = theta.mean(0)
    observed_fraction = left / parent.clamp_min(1)
    model_name = model_name or ("DTM" if isinstance(model, TreeDMVAE) else "LTN")
    metadata = bundle["metadata"]
    batch_labels = metadata.groupby("batch_idx")["batch_label"].first().to_dict()

    rows, calibration = [], []
    for batch in np.unique(all_batches[idx]):
        take = batches == int(batch)
        mask = active[take]
        if not bool(mask.any()):
            continue
        y = left[take][mask]
        p_obs = observed_fraction[take][mask]
        p_hat = expected[take][mask]
        lo, hi = low[take][mask], high[take][mask]
        pred = draws[:, take, :][:, mask]
        pit = ((pred < y).float().mean(0) + .5 * (pred == y).float().mean(0)).mean()
        rows.append({
            "model": model_name,
            "batch": str(batch_labels.get(int(batch), f"batch{batch}")),
            "n_samples": int(take.sum().item()),
            "active_splits": int(mask.sum().item()),
            "split_probability_rmse": float(torch.sqrt((p_obs - p_hat).square().mean()).item()),
            "count_interval_90_coverage": float(((y >= lo) & (y <= hi)).float().mean().item()),
            "predictive_pit_mean": float(pit.item()),
            **latent,
        })
        bins = torch.linspace(0, 1, 11, device=device)
        bin_id = torch.bucketize(p_hat, bins[1:-1])
        for b in range(10):
            in_bin = bin_id == b
            if int(in_bin.sum()) >= 8:
                calibration.append({
                    "model": model_name,
                    "batch": str(batch_labels.get(int(batch), f"batch{batch}")),
                    "predicted_split_probability": float(p_hat[in_bin].mean().item()),
                    "observed_split_fraction": float(p_obs[in_bin].mean().item()),
                    "n_splits": int(in_bin.sum().item()),
                })
    return pd.DataFrame(rows), pd.DataFrame(calibration)


def plot_posterior_diagnostics(summary, calibration, out_path, cohort_label):
    """A compact figure: calibration against real split counts, not priors."""
    import matplotlib.pyplot as plt

    models = list(summary["model"].drop_duplicates())
    colors = {"LTN": "#2f6c9e", "DTM": "#dd7d2a"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for model in models:
        part = summary[summary.model == model]
        axes[0].scatter(part["split_probability_rmse"], part["count_interval_90_coverage"],
                        s=70, label=model, color=colors.get(model), alpha=.85)
        for _, row in part.iterrows():
            axes[0].annotate(row["batch"].replace("_", " "),
                             (row["split_probability_rmse"], row["count_interval_90_coverage"]),
                             xytext=(4, 3), textcoords="offset points", fontsize=7)
    axes[0].axhline(.9, color="black", ls="--", lw=1, label="90% target")
    axes[0].set(xlabel="Posterior split-probability RMSE vs real counts",
                ylabel="Observed count coverage of 90% posterior interval",
                title="Actual-sample posterior coverage", ylim=(0, 1.04))
    axes[0].grid(alpha=.2); axes[0].legend(fontsize=8)

    for model in models:
        part = calibration[calibration.model == model]
        if len(part):
            axes[1].scatter(part.predicted_split_probability, part.observed_split_fraction,
                            s=np.sqrt(part.n_splits) * 4, alpha=.55, color=colors.get(model), label=model)
            axes[1].scatter(np.average(part.predicted_split_probability, weights=part.n_splits),
                            np.average(part.observed_split_fraction, weights=part.n_splits),
                            s=95, marker="X", color=colors.get(model))
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set(xlabel="Posterior-predicted split probability",
                ylabel="Real observed left-child fraction",
                title="Binned posterior calibration", xlim=(0, 1), ylim=(0, 1))
    axes[1].grid(alpha=.2); axes[1].legend(fontsize=8)

    long = summary.melt(id_vars=["model", "batch"],
                        value_vars=["median_q_u_sd", "median_q_eps_sd", "median_p_eps_sd"],
                        var_name="quantity", value_name="value").dropna()
    labels = {"median_q_u_sd": "q(u|x) SD", "median_q_eps_sd": "q(eps|x) SD",
              "median_p_eps_sd": "p(eps|z) SD"}
    for pos, (quantity, part) in enumerate(long.groupby("quantity")):
        offset = (pos - 1) * .18
        for model in models:
            values = part[part.model == model].value
            if len(values):
                axes[2].scatter(np.full(len(values), pos + offset), values, s=52,
                                color=colors.get(model), alpha=.82,
                                label=model if pos == 0 else None)
    axes[2].set(xticks=range(3), xticklabels=[labels[x] for x in labels],
                ylabel="Median posterior / decoded SD", title="Latent and LTN node-noise scale")
    axes[2].tick_params(axis="x", rotation=20); axes[2].grid(axis="y", alpha=.2); axes[2].legend(fontsize=8)
    fig.suptitle(f"{cohort_label}: do posteriors reproduce real tree splits?", y=1.03)
    fig.tight_layout()
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close(fig)
    return out_path


def adjusted_clr_batch_effect(metadata, props, source_study, target_study, *,
                              n_per_study=400, n_permutations=499, seed=42):
    """Permutation test of the residual study effect in CLR composition.

    Age, BMI and sex are first linearly removed from each CLR coordinate.  The
    reported partial R² is then the proportion of remaining CLR sum of squares
    explained by the two study labels.  It demonstrates a *study/batch
    difference* in the observed data; it does not establish that the difference
    is solely technical rather than unmeasured study biology.
    """
    work = metadata.reset_index(drop=True).copy()
    work["sample_index"] = np.arange(len(work))
    work["age"] = pd.to_numeric(work["age"], errors="coerce")
    work["BMI"] = pd.to_numeric(work["BMI"], errors="coerce")
    work["gender"] = work["gender"].astype(str).str.lower()
    work = work[work.study_name.isin([source_study, target_study])]
    work = work.dropna(subset=["age", "BMI"])
    work = work[work.gender.isin(["female", "male"])].copy()
    counts = work.study_name.value_counts()
    cap = min(n_per_study, int(counts.get(source_study, 0)), int(counts.get(target_study, 0)))
    if cap < 20:
        raise ValueError("Need at least 20 complete-covariate samples in each selected study.")
    rng = np.random.default_rng(seed)
    positions = []
    for study in (source_study, target_study):
        positions.extend(rng.choice(work.loc[work.study_name == study, "sample_index"], cap, replace=False))
    work = work.set_index("sample_index").loc[positions].reset_index()
    p = np.clip(np.asarray(props)[work.sample_index.to_numpy(dtype=int)], 1e-6, None)
    log_p = np.log(p); clr = log_p - log_p.mean(axis=1, keepdims=True)
    x = np.column_stack([
        np.ones(len(work)),
        (work.age - work.age.mean()) / work.age.std(),
        (work.BMI - work.BMI.mean()) / work.BMI.std(),
        (work.gender == "male").astype(float),
    ])
    residual = clr - x @ np.linalg.lstsq(x, clr, rcond=None)[0]
    labels = (work.study_name == target_study).to_numpy()

    def partial_r2(permuted_labels):
        centroid = residual.mean(axis=0)
        a, b = residual[~permuted_labels].mean(axis=0), residual[permuted_labels].mean(axis=0)
        ss_between = ((~permuted_labels).sum() * np.square(a - centroid).sum()
                      + permuted_labels.sum() * np.square(b - centroid).sum())
        ss_total = np.square(residual - centroid).sum()
        return ss_between / ss_total

    observed = partial_r2(labels)
    null = np.asarray([partial_r2(rng.permutation(labels)) for _ in range(n_permutations)])
    return pd.DataFrame([{
        "source_study": source_study, "target_study": target_study,
        "n_per_study": cap, "adjusted_clr_partial_r2": observed,
        "permutation_p_value": (1 + (null >= observed).sum()) / (n_permutations + 1),
        "adjusted_covariates": "age + BMI + sex",
    }])


def matched_cross_batch_pairs(metadata, *, n_pairs=12, age_tolerance=3.0,
                              bmi_tolerance=2.5, require_same_country=True,
                              region_map=None, source_study=None, target_study=None):
    """Greedily choose non-overlapping, demographically close cross-batch pairs.

    All retained samples need age, BMI, gender and country.  Exact country is
    the default (stronger than the requested shared macroregion); turn it off to
    allow same-macroregion pairs when a cohort has no repeated country.
    """
    region_map = {**DEFAULT_MACROREGION, **(region_map or {})}
    work = metadata.reset_index(drop=True).copy()
    work["sample_index"] = np.arange(len(work))
    work["age"] = pd.to_numeric(work["age"], errors="coerce")
    work["BMI"] = pd.to_numeric(work["BMI"], errors="coerce")
    work["gender"] = work["gender"].astype(str).str.lower()
    work["macroregion"] = work["country"].map(region_map).fillna("Other")
    work = work.dropna(subset=["age", "BMI", "country", "gender", "batch_idx"])
    work = work[work.gender.isin(["female", "male"])].copy()
    if source_study is not None or target_study is not None:
        if not (source_study and target_study):
            raise ValueError("Set both source_study and target_study, or neither.")
        work = work[work.study_name.isin([source_study, target_study])].copy()
    candidates = []
    for left_batch, right_batch in combinations(sorted(work.batch_idx.unique()), 2):
        left = work[work.batch_idx == left_batch]
        right = work[work.batch_idx == right_batch]
        merged = left.merge(right, on=["macroregion", "gender"], suffixes=("_source", "_target"))
        if require_same_country:
            merged = merged[merged.country_source == merged.country_target]
        merged = merged[(merged.age_source.sub(merged.age_target).abs() <= age_tolerance)
                        & (merged.BMI_source.sub(merged.BMI_target).abs() <= bmi_tolerance)]
        if merged.empty:
            continue
        merged["match_distance"] = (merged.age_source.sub(merged.age_target).abs() / age_tolerance
                                    + merged.BMI_source.sub(merged.BMI_target).abs() / bmi_tolerance)
        candidates.append(merged)
    if not candidates:
        raise ValueError("No matched cross-batch pairs meet the current demographic tolerances.")
    candidates = pd.concat(candidates, ignore_index=True).sort_values("match_distance")
    selected, used = [], set()
    for _, row in candidates.iterrows():
        source, target = int(row.sample_index_source), int(row.sample_index_target)
        if source in used or target in used:
            continue
        used.update([source, target])
        selected.append({
            "pair": len(selected) + 1, "source_idx": source, "target_idx": target,
            "source_batch": row.batch_label_source, "target_batch": row.batch_label_target,
            "source_batch_idx": int(row.batch_idx_source), "target_batch_idx": int(row.batch_idx_target),
            "country": row.country_source, "macroregion": row.macroregion,
            "gender": row.gender, "source_age": row.age_source, "target_age": row.age_target,
            "source_BMI": row.BMI_source, "target_BMI": row.BMI_target,
            "age_difference": abs(row.age_source - row.age_target),
            "BMI_difference": abs(row.BMI_source - row.BMI_target),
            "match_distance": row.match_distance,
        })
        if len(selected) == n_pairs:
            break
    pairs = pd.DataFrame(selected)
    if len(pairs) < n_pairs:
        raise ValueError(f"Only {len(pairs)} non-overlapping pairs are available; requested {n_pairs}.")
    return pairs


@torch.no_grad()
def _counterfactual_draws(model, source_counts, source_batches, target_batches, n_draws):
    mu, _ = model.encode(source_counts, source_batches)
    n = source_counts.shape[0]
    u = mu.repeat(n_draws, 1)
    target = target_batches.repeat(n_draws)
    z = model._apply_uz(u, target)
    props = model._gated_props(z, target, apply_gate=True)
    return props.reshape(n_draws, n, -1)


@torch.no_grad()
def counterfactual_quality(run_dir, root, pairs, *, n_draws=96, model_name=None):
    """Decode each source posterior mean in its matched target batch.

    The endpoint is the *real matched target sample*, not a model-generated
    reference.  Positive Bray-Curtis improvement means the counterfactual moved
    closer to that real target than the untransformed real source was.
    """
    _, bundle, model, device = load_fitted_run(run_dir, root)
    dataset = bundle["dataset"]
    model_name = model_name or ("DTM" if isinstance(model, TreeDMVAE) else "LTN")
    source_idx = pairs.source_idx.to_numpy(dtype=int)
    target_idx = pairs.target_idx.to_numpy(dtype=int)
    source_counts = dataset.counts[source_idx].to(device)
    source_batches = bundle["b_n"][source_idx].to(device)
    target_batches = bundle["b_n"][target_idx].to(device)
    source_props = dataset.props[source_idx].cpu().numpy()
    target_props = dataset.props[target_idx].cpu().numpy()
    draws = _counterfactual_draws(model, source_counts, source_batches, target_batches, n_draws)
    draw_props = draws.cpu().numpy()
    draw_counts = sample_counts(draws.reshape(-1, draws.shape[-1]), depth=model.count_depth)
    draw_counts = draw_counts.reshape(n_draws, len(pairs), -1).cpu().numpy()

    rows = []
    for i, pair in pairs.reset_index(drop=True).iterrows():
        bc_source = braycurtis(source_props[i], target_props[i])
        bc_draws = np.asarray([braycurtis(p, target_props[i]) for p in draw_props[:, i]])
        target_richness = int((dataset.counts[target_idx[i]].cpu().numpy() > 0).sum())
        cf_richness = (draw_counts[:, i] > 0).sum(axis=1)
        rows.append({
            **pair.to_dict(), "model": model_name,
            "source_real_to_target_real_bray": bc_source,
            "counterfactual_to_target_real_bray": bc_draws.mean(),
            "counterfactual_bray_q05": np.quantile(bc_draws, .05),
            "counterfactual_bray_q95": np.quantile(bc_draws, .95),
            "bray_improvement_over_real_source": bc_source - bc_draws.mean(),
            "target_real_richness": target_richness,
            "counterfactual_richness_mean": cf_richness.mean(),
            "counterfactual_richness_abs_error": abs(cf_richness.mean() - target_richness),
            "target_real_zero_fraction": float((dataset.counts[target_idx[i]].cpu().numpy() == 0).mean()),
            "counterfactual_zero_fraction_mean": float((draw_counts[:, i] == 0).mean()),
        })
    return pd.DataFrame(rows), np.asarray(bundle["taxa"]), bundle["metadata"]


def plot_counterfactual_quality(results, out_path, cohort_label):
    """Side-by-side LTN/DTM panels with real source and real target explicit."""
    import matplotlib.pyplot as plt

    models = list(results.model.drop_duplicates())
    colors = {"LTN": "#2f6c9e", "DTM": "#dd7d2a"}
    fig, axes = plt.subplots(len(models), 2, figsize=(15, 4.8 * len(models)), squeeze=False)
    for row, model in enumerate(models):
        part = results[results.model == model].sort_values("pair")
        x = np.arange(len(part))
        ax = axes[row, 0]
        for i, (_, item) in enumerate(part.iterrows()):
            ax.plot([0, 1], [item.source_real_to_target_real_bray,
                            item.counterfactual_to_target_real_bray], color=".72", lw=1)
        ax.scatter(np.zeros(len(part)), part.source_real_to_target_real_bray, color=".28", s=38,
                   label="Real source → matched real target")
        ax.scatter(np.ones(len(part)), part.counterfactual_to_target_real_bray,
                   color=colors.get(model), s=48, label="Counterfactual → matched real target")
        ax.set(xlim=(-.35, 1.35), ylim=(0, 1), xticks=[0, 1],
               xticklabels=["Real source", "Counterfactual"],
               ylabel="Bray-Curtis distance to matched real target",
               title=f"{model}: matched-target compositional quality")
        ax.grid(axis="y", alpha=.2); ax.legend(fontsize=8, loc="upper right")

        ax = axes[row, 1]
        width = .36
        ax.bar(x - width / 2, part.target_real_richness, width, color=".28", label="Matched real target")
        ax.bar(x + width / 2, part.counterfactual_richness_mean, width,
               color=colors.get(model), label="Counterfactual mean")
        ax.set(xticks=x, xticklabels=[str(v) for v in part.pair],
               xlabel="Matched pair", ylabel="Non-zero taxa at evaluation depth",
               title=f"{model}: alpha diversity against real targets")
        ax.grid(axis="y", alpha=.2); ax.legend(fontsize=8)
    fig.suptitle(f"{cohort_label}: cross-batch matched-sample counterfactuals", y=1.01)
    fig.tight_layout()
    out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight"); plt.close(fig)
    return out_path

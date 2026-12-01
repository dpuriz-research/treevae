#!/usr/bin/env python
"""Score the selected LTN temperature controls with the thesis RDR h^2 metric.

One array task handles one cohort x sampling seed x selected control and writes
one JSON file.  This keeps the expensive RDR fits independent and makes the
75-cell job restartable.  ``--aggregate`` combines those JSON files after the
array finishes; it fails if any expected cell is absent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from treevae.loader import build_model  # noqa: E402
from treevae.tree import sample_counts  # noqa: E402

from evaluate_paper_metrics import (  # noqa: E402
    RDR_CAP_PER_BATCH,
    RDR_EPOCHS,
    _hellinger2_equal_batch,
)
from ltn_temperature_investigation import (  # noqa: E402
    energy,
    posterior_parts,
    prior_parts,
    split_indices,
    transform,
)


OUT = ROOT / "outputs" / "sec331_investigation_20260908"
COHORTS = (
    "combined4",
    "combined10",
    "disease_nonnewborn",
    "healthy_nonnewborn",
    "hmc_qc",
)
SEEDS = (201, 202, 203)
CONTROLS = ("baseline", "node", "leaf", "residual", "tail")
RDR_SEED = 0
PRIOR_DRAWS = 128
POSTERIOR_ROWS_PER_BATCH = 32
POSTERIOR_REPS = 4


def selected_settings(cohort: str) -> dict[str, tuple[str, float, float]]:
    path = OUT / f"{cohort}_temperature_selected.json"
    raw = json.loads(path.read_text())["settings"]
    settings = {str(k): (str(k), float(t), float(c)) for k, t, c in raw}
    missing = set(CONTROLS) - set(settings)
    extra = set(settings) - set(CONTROLS)
    if missing or extra:
        raise RuntimeError(
            f"{path}: expected controls {CONTROLS}; missing={sorted(missing)}, "
            f"extra={sorted(extra)}")
    return settings


def task_plan(cohorts: tuple[str, ...] = COHORTS) -> list[dict]:
    """Task list, optionally restricted to some cohorts.

    ``--cohorts`` exists so cMD and HMC can be separate SLURM arrays with their
    own walltime, as the rest of the sweep does. Indices are relative to the
    FILTERED plan, so each array counts from 0; ``--aggregate`` always uses the
    full plan and therefore still requires every cell.
    """
    unknown = set(cohorts) - set(COHORTS)
    if unknown:
        raise SystemExit(f"unknown cohorts: {sorted(unknown)}")
    jobs = []
    for cohort in cohorts:
        settings = selected_settings(cohort)
        for seed in SEEDS:
            for control in CONTROLS:
                _, temp, cutoff = settings[control]
                jobs.append({
                    "cohort": cohort,
                    "seed": seed,
                    "control": control,
                    "temperature": temp,
                    "cutoff": cutoff,
                })
    return jobs


def result_path(job: dict) -> Path:
    return OUT / (
        f"{job['cohort']}_temperature_h2_{job['control']}_"
        f"seed{job['seed']}.json")


def _balanced_pair(real: np.ndarray, generated: np.ndarray, batch: int,
                   rng: np.random.Generator):
    n = min(len(real), len(generated), RDR_CAP_PER_BATCH)
    if n < 6:
        return None
    ri = (rng.choice(len(real), n, replace=False)
          if len(real) > n else np.arange(n))
    gi = (rng.choice(len(generated), n, replace=False)
          if len(generated) > n else np.arange(n))
    labels = np.full(n, batch, dtype=int)
    return real[ri], generated[gi], labels


def score(job: dict, overwrite: bool = False) -> dict:
    out = result_path(job)
    if out.exists() and not overwrite:
        return json.loads(out.read_text())

    winners = pd.read_csv(OUT / "winners.csv")
    row = winners[(winners.cohort == job["cohort"])
                  & (winners.family == "ltn")].iloc[0]
    run = ROOT / "outputs" / "sec331" / job["cohort"] / row.run_name
    checkpoint = torch.load(run / "best_model.pt", map_location="cpu",
                            weights_only=False)
    bundle = torch.load(OUT / f"{job['cohort']}_bundle.pt",
                        map_location="cpu", weights_only=False)
    if checkpoint["taxa"] != bundle["taxa"]:
        raise RuntimeError(f"taxa mismatch between {run} and cached bundle")

    model = build_model(checkpoint, bundle, device="cpu")
    if model.psi_dist != "legacy" or model.zero_inflated \
            or model.sample_mode != "iid":
        raise RuntimeError("temperature scorer expects legacy, ungated iid LTN")
    model.eval()

    cohort = job["cohort"]
    seed = int(job["seed"])
    spec = (job["control"], float(job["temperature"]), float(job["cutoff"]))
    counts_all = bundle["dataset"].counts
    splits = split_indices(bundle["dataset"].b_n.numpy())
    prior_real, prior_gen, prior_b = [], [], []
    post_real, post_gen, post_b = [], [], []
    # Bray-Curtis / richness are recomputed with the ORIGINAL estimators as a
    # drift check, not because the tables need them again: the published BC
    # numbers were produced on a different machine, and a torch RNG stream that
    # differs across platforms would silently pair this h^2 with other draws.
    # Matching BC to the existing <cohort>_temperature_evaluation.csv is what
    # licenses reporting the two side by side.
    check: dict[str, list[float]] = {
        "gen_bray_curtis": [], "gen_richness_sq": [],
        "gt_bray_curtis": [], "gt_richness_sq": [],
    }

    with torch.no_grad():
        for batch, (_, eval_idx) in splits.items():
            # Preserve the original temperature experiment's sampling sequence:
            # it selected a 64-row Bray--Curtis cloud before selecting the
            # posterior rows. The first draw is retained solely to advance RNG.
            draw_rng = np.random.default_rng(seed * 1000 + batch)
            bc_idx = draw_rng.choice(eval_idx, min(64, len(eval_idx)),
                                     replace=False)
            pp = draw_rng.choice(
                eval_idx, min(POSTERIOR_ROWS_PER_BATCH, len(eval_idx)),
                replace=False)

            real_counts = counts_all[eval_idx]
            real_props = (real_counts / real_counts.sum(-1, keepdim=True)).numpy()

            mu, eps, depth = prior_parts(
                model, batch, PRIOR_DRAWS, seed=seed * 1000 + batch)
            p = transform(model, mu, eps, spec)
            torch.manual_seed(seed * 1000 + batch + 800000)
            gen_counts = sample_counts(p, depth)
            gen_props = (gen_counts / gen_counts.sum(-1, keepdim=True)).numpy()

            bc_real = counts_all[bc_idx]
            bc_real = (bc_real / bc_real.sum(-1, keepdim=True)).numpy()
            check["gen_bray_curtis"].append(
                float(energy(bc_real, gen_props[:64], "bray")))
            real_rich = (real_counts > 0).sum(-1).numpy().mean()
            gen_rich = (gen_counts > 0).sum(-1).numpy().mean()
            check["gen_richness_sq"].append(float((gen_rich - real_rich) ** 2))

            h2_rng = np.random.default_rng(seed * 1_000_000 + batch)
            paired = _balanced_pair(real_props, gen_props, batch, h2_rng)
            if paired is not None:
                real, generated, labels = paired
                prior_real.append(real)
                prior_gen.append(generated)
                prior_b.append(labels)

            x = counts_all[pp]
            real_post = (x / x.sum(-1, keepdim=True)).numpy()
            post_mu, post_eps, post_depth = posterior_parts(
                model, x, batch, POSTERIOR_REPS,
                seed=seed * 1000 + batch + 400000)
            q = transform(model, post_mu, post_eps, spec)
            torch.manual_seed(seed * 1000 + batch + 1200000)
            recon_counts = sample_counts(q, post_depth).reshape(
                POSTERIOR_REPS, len(x), -1)
            recon_all = (recon_counts
                         / recon_counts.sum(-1, keepdim=True)).numpy()
            check["gt_bray_curtis"].append(float(
                (np.abs(recon_all - real_post[None, :, :]).sum(-1) * .5).mean()))
            check["gt_richness_sq"].append(float(
                (((recon_counts > 0).sum(-1).numpy()
                  - (x > 0).sum(-1).numpy()[None, :]) ** 2).mean()))

            recon_props = recon_all[0]
            paired = _balanced_pair(real_post, recon_props, batch, h2_rng)
            if paired is not None:
                real, generated, labels = paired
                post_real.append(real)
                post_gen.append(generated)
                post_b.append(labels)

    if not prior_real or not post_real:
        raise RuntimeError(f"{cohort}: no batches large enough for RDR scoring")

    prior_labels = np.concatenate(prior_b)
    post_labels = np.concatenate(post_b)
    gen_h2 = _hellinger2_equal_batch(
        np.concatenate(prior_real), np.concatenate(prior_gen),
        prior_labels, prior_labels.copy(), RDR_SEED)
    gt_h2 = _hellinger2_equal_batch(
        np.concatenate(post_real), np.concatenate(post_gen),
        post_labels, post_labels.copy(), RDR_SEED)

    result = {
        **job,
        "run_name": str(row.run_name),
        "gen_hellinger2_equal_batch": float(gen_h2),
        "gt_hellinger2_equal_batch": float(gt_h2),
        # equal-batch means of the original estimators, for the drift check
        **{f"check_{k}": float(np.mean(v)) for k, v in check.items()},
        "n_batches_scored": len(prior_b),
        "prior_rows_per_side": int(sum(len(x) for x in prior_real)),
        "posterior_rows_per_side": int(sum(len(x) for x in post_real)),
        "rdr_cap_per_batch": RDR_CAP_PER_BATCH,
        "rdr_epochs": RDR_EPOCHS,
        "rdr_seed": RDR_SEED,
        "prior_draws_per_batch": PRIOR_DRAWS,
        "posterior_rows_per_batch": POSTERIOR_ROWS_PER_BATCH,
        "posterior_reps": POSTERIOR_REPS,
    }
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def aggregate() -> None:
    jobs = task_plan()
    missing = [str(result_path(job)) for job in jobs if not result_path(job).exists()]
    if missing:
        preview = "\n".join(missing[:10])
        raise SystemExit(
            f"cannot aggregate: {len(missing)} of {len(jobs)} cells missing\n{preview}")
    rows = [json.loads(result_path(job).read_text()) for job in jobs]
    detail = pd.DataFrame(rows).sort_values(["cohort", "control", "seed"])
    detail.to_csv(OUT / "temperature_h2_all_seeds.csv", index=False)

    metrics = ["gen_hellinger2_equal_batch", "gt_hellinger2_equal_batch",
               "check_gen_bray_curtis", "check_gen_richness_sq",
               "check_gt_bray_curtis", "check_gt_richness_sq"]
    summary = (detail.groupby(
        ["cohort", "control", "temperature", "cutoff"], as_index=False)[metrics]
        .agg(["mean", "std"]))
    summary.columns = [
        "_".join(str(x) for x in col if x).rstrip("_")
        if isinstance(col, tuple) else str(col)
        for col in summary.columns
    ]
    summary.to_csv(OUT / "temperature_h2_summary.csv", index=False)
    for cohort in COHORTS:
        summary[summary.cohort == cohort].to_csv(
            OUT / f"{cohort}_temperature_h2.csv", index=False)
    print(summary.to_string(index=False))
    _drift_report(summary)


def _drift_report(summary: pd.DataFrame) -> None:
    """Compare the recomputed Bray--Curtis with the published temperature run.

    The h^2 columns are only comparable with the Bray--Curtis table if both were
    drawn from the same RNG stream. A nonzero drift here means this job's draws
    differ from the ones behind ``<cohort>_temperature_evaluation.csv`` -- the
    h^2 values are still valid, but they describe different samples.
    """
    rows = []
    for cohort in COHORTS:
        path = OUT / f"{cohort}_temperature_evaluation.csv"
        if not path.exists():
            continue
        ref = pd.read_csv(path)
        got = summary[summary.cohort == cohort]
        for _, r in got.iterrows():
            m = ref[(ref.control == r.control)
                    & (ref.temperature == r.temperature)
                    & (ref.cutoff == r.cutoff)]
            if m.empty:
                continue
            for key, col in (("gen_bray_curtis", "check_gen_bray_curtis_mean"),
                             ("gt_bray_curtis", "check_gt_bray_curtis_mean")):
                rows.append({"cohort": cohort, "control": r.control,
                             "metric": key,
                             "published": float(m.iloc[0][key]),
                             "recomputed": float(r[col])})
    if not rows:
        print("drift check: no published temperature CSVs to compare against")
        return
    d = pd.DataFrame(rows)
    d["abs_diff"] = (d.published - d.recomputed).abs()
    d.to_csv(OUT / "temperature_h2_drift_check.csv", index=False)
    worst = d.sort_values("abs_diff", ascending=False).head(5)
    print(f"\ndrift check over {len(d)} cells: max |diff| = "
          f"{d.abs_diff.max():.2e}, median = {d.abs_diff.median():.2e}")
    print(worst.to_string(index=False))
    if d.abs_diff.max() > 1e-6:
        print("WARNING: draws differ from the published Bray--Curtis run; the "
              "h^2 columns describe different samples than that table.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--count", action="store_true",
                        help="print the number of tasks and exit; the sbatch "
                             "wrappers use it to refuse a mismatched --array")
    parser.add_argument("--cohorts", default=",".join(COHORTS),
                        help="comma-separated subset of cohorts to plan over")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)

    jobs = task_plan(tuple(c for c in args.cohorts.split(",") if c))
    if args.count:
        print(len(jobs))
        return
    if args.list_tasks:
        for i, job in enumerate(jobs):
            print(i, json.dumps(job, sort_keys=True))
        return
    if args.aggregate:
        aggregate()
        return
    if args.task_index is None or not 0 <= args.task_index < len(jobs):
        raise SystemExit(f"--task-index must be in [0, {len(jobs) - 1}]")
    result = score(jobs[args.task_index], overwrite=args.overwrite)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

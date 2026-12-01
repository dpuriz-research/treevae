"""Frozen-checkpoint pilot. Predict withheld reads from the remaining reads of a test specimen."""
import argparse
import hashlib
import json
import logging
import os
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from evaluate_cov_frobenius import load_run
from treevae.tree import tree_ratio_to_proportions


DRAWS = 64
CAP_PER_STUDY = 32
COHORTS = ("hmc_qc", "healthy_nonnewborn")


def predictions(model, family, observed, study):
    """Return paired fresh and specimen-conditioned composition draws at identical z."""
    h = model._enc_hidden(observed, study)
    mu, logvar, factor = model._posterior(h)
    if factor is not None:
        raise ValueError("This pilot expects diagonal Gaussian encoder checkpoints")
    u = model.reparam(mu.repeat(DRAWS, 1), logvar.repeat(DRAWS, 1))
    s = study.repeat(DRAWS)
    z = model._apply_uz(u, s)
    fresh = model._gated_props(z, s, False)
    if family == "dtm":
        a, b, _ = model.decode(z, s)
        left = observed @ model.left_mask.T
        right = observed @ model.parent_mask.T - left
        split = torch.distributions.Beta(a + left.repeat(DRAWS, 1),
                                         b + right.repeat(DRAWS, 1)).sample()
        updated = tree_ratio_to_proportions(torch.logit(split, eps=1e-6),
                                            model.left_mask, model.parent_mask)
    else:
        residual = model.psi_residual
        mean, logvar = residual.posterior(h)
        eps = residual.sample(mean.repeat(DRAWS, 1), logvar.repeat(DRAWS, 1))
        updated = model._gated_props(z, s, False, eps=eps)
    return {f"{family}_{mode}": p.reshape(DRAWS, len(study), -1)
            for mode, p in (("fresh", fresh), ("updated", updated))}


def score(draws, target):
    """One-read marginal log score and detection probability at the withheld depth."""
    p = draws.double()
    if not torch.isfinite(p).all() or (p < 0).any() or not torch.allclose(
            p.sum(-1), torch.ones_like(p[..., 0]), atol=1e-5):
        raise ValueError("Invalid predictive composition")
    mean = p.mean(0)
    # A fixed, negligible uniform admixture makes the single-read score finite.
    safe = (1 - 1e-12) * mean + 1e-12 / mean.shape[-1]
    depth = target.sum(-1, keepdim=True)
    freq = target / depth
    detected = (-torch.expm1(depth * torch.log1p(-p.clamp(max=1)))).mean(0)
    return dict(read_nll=-(freq * safe.log()).sum(-1).mean().item(),
                bc_of_predictive_mean=(mean - freq).abs().sum(-1).mean().item() / 2,
                detection_brier=(detected - (target > 0).double()).square().mean().item(),
                mean_richness_error=(detected.sum(-1) - (target > 0).sum(-1)).mean().item())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    cache = OrderedDict()
    options = SimpleNamespace(tail_temp=1., tail_cutoff=.001, min_batch_n=1, require_holdout=True)
    root = Path(__file__).resolve().parents[1]
    base = root / "outputs/decoder_refit" / f"s{args.seed}" / args.cohort
    ltn_cov = "diag" if args.cohort == "hmc_qc" else "glasso1"
    models, ckpts = {}, {}
    reference = None
    for family, arm in (("dtm", "dtm"), ("ltn", f"ltn_{ltn_cov}")):
        run = base / f"{args.cohort}_{arm}_uzmhattn"
        model, bundle, batches, kind, cfg, test = load_run(run, cache, options, logging.getLogger())
        if (cfg["holdout"]["seed"] != args.seed or cfg["zero_inflated"]
                or cfg.get("sample_mode") != "iid"
                or kind != {"dtm": "dm_tree", "ltn": "tree"}[family]):
            raise ValueError(f"Unexpected checkpoint {run}")
        if reference is None:
            reference, test_rows = bundle, test
        elif bundle is not reference or not np.array_equal(test_rows, test):
            raise ValueError("Checkpoints do not share a cohort, counts and test split")
        models[family] = model
        ckpts[family] = dict(path=str(run.relative_to(root)),
                             sha256=hashlib.sha256((run / "best_model.pt").read_bytes()).hexdigest())

    ds = bundle["dataset"]
    labels = ds.b_n.numpy()
    records = []
    for b in batches:
        rng = np.random.default_rng([20261122, args.seed, int(b)])
        candidates = np.flatnonzero(test & (labels == b))
        rows = np.sort(rng.choice(candidates, min(len(candidates), CAP_PER_STUDY), replace=False))
        x = ds.counts[rows]
        if (x < 0).any() or not torch.equal(x, x.round()):
            raise ValueError("Read splitting requires nonnegative integer counts")
        observed = torch.from_numpy(rng.binomial(x.numpy().astype(np.int64), .5)).to(x.dtype)
        target = x - observed
        valid = (target.sum(-1) > 0) & (observed.sum(-1) > 0)
        observed, target = observed[valid], target[valid].double()
        if not len(target):
            raise ValueError(f"No usable specimens for study {b}")
        study = ds.b_n[rows][valid]
        smooth = observed.double() + .5
        draws = {"smoothed_specimen": (smooth / smooth.sum(-1, keepdim=True))[None]}
        pool = np.flatnonzero(~test & (labels == b))
        idx = rng.choice(pool, size=(DRAWS, len(study)))
        boot = ds.counts[idx].double()
        draws["study_bootstrap"] = boot / boot.sum(-1, keepdim=True)
        for family, model in models.items():
            torch.manual_seed(20261122 + args.seed * 1000 + int(b))
            draws.update(predictions(model, family, observed, study))
        for method, p in draws.items():
            records.append(dict(study=int(b), method=method, n=len(study),
                                excluded=len(rows)-len(study), **score(p, target)))
    out = args.out / args.cohort / f"s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(records)
    metrics = ["read_nll", "bc_of_predictive_mean", "detection_brier", "mean_richness_error"]
    if not np.isfinite(frame[metrics].to_numpy()).all():
        raise ValueError("Non-finite evaluation score")
    frame.to_csv(out / "per_study.csv", index=False)
    summary = frame.groupby("method")[metrics].mean()
    summary.to_csv(out / "summary.csv")
    receipt = dict(checkpoints=ckpts, split_seed=args.seed, cohort=args.cohort,
                   cap_per_study=CAP_PER_STUDY, draws=DRAWS, studies=len(batches),
                   read_split="Bernoulli(0.5) per read", version=1,
                   specimens=int(frame[frame.method == "dtm_updated"].n.sum()))
    (out / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()

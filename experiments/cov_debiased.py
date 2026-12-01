#!/usr/bin/env python
"""Debiased covariance distance between real and generated compositions.

WHY. The thesis's off-diagonal Frobenius distance F (evaluate_cov_frobenius)
is a plug-in: under a perfect generator it equals the sampling-noise floor, not
0, and that floor is most of the scale at per-study sample sizes (real held-out
vs real training rows scored 0.81 of the zero-covariance reference on the full
healthy cohort; column-shuffled rows, which have NO between-taxon dependence,
scored 0.92). It also sums over j != k, so every taxon pair is counted twice.

WHAT. Per study b, with X = real held-out rows and Y = generated rows, both in
CLR coordinates (eps = 1e-6, the project convention) and, secondarily, raw
proportions:

    D2_b(j,k) = U_X(j,k) + U_Y(j,k) - 2 S_X(j,k) S_Y(j,k)

where S is the ddof=1 sample covariance and U(j,k) the U-statistic estimate of
sigma_jk^2 (unbiased for any distribution; checked against brute force in
tests/test_cov_debiased.py). D2_b is unbiased for (Sigma_X - Sigma_Y)_jk^2
when X and Y are independent. Reported parts, each pair counted ONCE:

    off   sum_{j<k} D2(j,k)            dependence between taxa
    diag  sum_j     D2(j,j)            per-taxon variances (a marginal property)
    full  diag + 2 off                 the ordinary Frobenius norm^2
    vech  diag + off                   every distinct entry once

Each is divided by the same part of the real covariance (sum of U_X), so
0 = matches the real covariance, 1 = no better than predicting zero for that
part. Studies enter with equal weight: mean_b D2_b / mean_b N2_b.

Reference rows (prior mode), from the same study's TRAINING rows:
    train     the training rows themselves      (true dependence; should be ~0)
    shuffled  each taxon column permuted, rows renormalised (no dependence)

Posterior mode compares the real rows with their own reconstructions, which
are NOT independent of them; there the real sample covariance is the target,
so the distance is a plain plug-in ||S_X - S_Y||^2 over unique pairs (Y has
n_rows x M draws, so its own noise is small), normalised the same way.

    python experiments/cov_debiased.py --manifest experiments/covd_runs.tsv --task 0 --n-tasks 64
    python experiments/cov_debiased.py --run-dir <run> [--mode prior] [--tail-temp 0 --tail-cutoff 1e-4]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

MEASURE = "covd_v1_debiased_unique_pairs"
CLR_EPS = 1e-6
PARTS = ("off", "diag", "full", "vech")
GEN_FLOOR, POST_CAP, POST_DRAWS, MIN_BATCH_N, SEED = 500, 300, 10, 15, 7000


# ── the statistic ────────────────────────────────────────────────────────────

def u_and_s(X: np.ndarray):
    """(U, S): U[j,k] is the U-statistic estimate of sigma_jk^2, S the ddof=1
    sample covariance. Needs n >= 4."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if n < 4:
        raise ValueError(f"need >= 4 rows for the unbiased estimator, got {n}")
    C = X - X.mean(0)
    S = C.T @ C / (n - 1)
    d = np.diag(S)
    Q = (C ** 2).T @ (C ** 2) / (n - 1)
    a = (n - 1) / (n * (n - 2) * (n - 3))
    return a * ((n - 1) * (n - 2) * S ** 2 + np.outer(d, d) - n * Q), S


def _parts(E: np.ndarray) -> dict:
    iu = np.triu_indices(E.shape[0], 1)
    off, diag = float(E[iu].sum()), float(np.trace(E))
    return {"off": off, "diag": diag, "full": diag + 2 * off, "vech": diag + off}


def debiased_terms(X: np.ndarray, Y: np.ndarray) -> dict:
    """Unbiased squared distances between Cov(X) and Cov(Y) by part, plus the
    unbiased squared norms of Cov(X) (the zero-covariance reference)."""
    UX, SX = u_and_s(X)
    UY, SY = u_and_s(Y)
    D = _parts(UX + UY - 2 * SX * SY)
    N = _parts(UX)
    return {**{f"d2_{k}": v for k, v in D.items()}, **{f"n2_{k}": v for k, v in N.items()}}


def plugin_terms(X: np.ndarray, Y: np.ndarray) -> dict:
    """Plug-in squared distances (posterior mode: X is the target itself)."""
    SX = np.cov(np.asarray(X, np.float64), rowvar=False)
    SY = np.cov(np.asarray(Y, np.float64), rowvar=False)
    D, N = _parts((SX - SY) ** 2), _parts(SX ** 2)
    return {**{f"d2_{k}": v for k, v in D.items()}, **{f"n2_{k}": v for k, v in N.items()}}


def to_space(P: np.ndarray, space: str) -> np.ndarray:
    from treevae.eval_metrics import clr
    return clr(P, eps=CLR_EPS).astype(np.float64) if space == "clr" else np.asarray(P, np.float64)


def aggregate(rows: list[dict], prefix: str) -> dict:
    """Equal-weight mean over studies: mean_b d2 / mean_b n2, per part."""
    out = {}
    for part in PARTS:
        d = np.mean([r[f"{prefix}d2_{part}"] for r in rows])
        n = np.mean([r[f"{prefix}n2_{part}"] for r in rows])
        out[f"{prefix}rel_{part}"] = float(d / n)
    return out


# ── scoring one run ──────────────────────────────────────────────────────────

def _props(counts):
    return (counts / counts.sum(-1, keepdim=True)).numpy()


def score(run_dir: Path, mode: str, tail_temp: float, tail_cutoff: float, sampling: str,
          family: str, cache: OrderedDict, log) -> dict:
    import torch
    import evaluate_cov_frobenius as ecf
    policy=ROOT/'outputs/thesis_completion_20261110/execution_policy.json'
    frozen=policy.exists() and json.loads(policy.read_text()).get('clr_covariance_frozen',False)
    spaces=('prop',) if frozen else ('clr','prop')
    args = argparse.Namespace(tail_temp=tail_temp, tail_cutoff=tail_cutoff,
                              min_batch_n=MIN_BATCH_N, require_holdout=True)
    loaded = ecf.load_run(run_dir, cache, args, log)
    if loaded is None:
        raise RuntimeError(f"{run_dir}: not scorable")
    model, bundle, batches, _, cfg, test = loaded
    counts, st = bundle["dataset"].counts, bundle["dataset"].b_n
    s = st.numpy()
    rng = np.random.default_rng(SEED)
    rows = []
    ctx = None
    if sampling != "stochastic":
        from sampling_controls import sampling_control
        ctx = sampling_control(model, family, sampling)
        ctx.__enter__()
    try:
        for b in batches:
            idx = np.flatnonzero((s == b) & test)
            real = _props(counts[idx])
            rec = {"batch": int(b), "n_real": len(idx)}
            torch.manual_seed(SEED + int(b))
            if mode == "prior":
                with torch.no_grad():
                    _, g = model.generate(batch_id=int(b), n=max(len(idx), GEN_FLOOR),
                                          mode="prior", return_counts=True)
                gen = _props(g)
                rec["n_gen"] = len(gen)
                for sp in spaces:
                    for k, v in debiased_terms(to_space(real, sp), to_space(gen, sp)).items():
                        rec[f"{sp}_{k}"] = v
                # same draws, the thesis's other two prior measures
                from evaluate_paper_metrics import bray_curtis, energy_distance
                rec["bc_energy"] = energy_distance(real, gen, bray_curtis, 500,
                                                   np.random.default_rng(SEED + int(b)))
                rec["rich_sq"] = float(((real > 0).sum(1).mean() - (gen > 0).sum(1).mean()) ** 2)
                tr = _props(counts[np.flatnonzero((s == b) & ~test)])
                sh = np.stack([rng.permutation(tr[:, k]) for k in range(tr.shape[1])], 1)
                sh = sh / np.clip(sh.sum(1, keepdims=True), 1e-12, None)
                for ref, Y in (("train", tr), ("shuffled", sh)):
                    for sp in spaces:
                        for k,v in debiased_terms(to_space(real,sp),to_space(Y,sp)).items():
                            rec[f"ref_{ref}_{sp}_{k}"]=v
            else:
                if len(idx) > POST_CAP:
                    idx = np.sort(rng.choice(idx, POST_CAP, replace=False))
                    real = _props(counts[idx])
                with torch.no_grad():
                    rep = model.reconstruct_predictive(counts[idx], st[idx], n_rep=POST_DRAWS,
                                                       cov_free=False)
                rep = _props(rep)                                  # (M, n, K)
                gen = rep.reshape(-1, real.shape[1])
                rec["n_gen"] = len(gen)
                # paired Bray-Curtis: each real row against its own M reconstructions
                rec["bc_paired"] = float((0.5 * np.abs(rep - real[None]).sum(-1)).mean())
                for sp in spaces:
                    for k, v in plugin_terms(to_space(real, sp), to_space(gen, sp)).items():
                        rec[f"{sp}_{k}"] = v
            rows.append(rec)
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    out = {"measure": MEASURE, "mode": mode, "sampling": sampling, "tail_temp": tail_temp,
           "tail_cutoff": tail_cutoff, "n_batches": len(rows), "eval_split": "test",
           "train_seed": cfg.get("train_seed"), "clr_eps": CLR_EPS,
           "estimator": "unbiased U-statistic" if mode == "prior" else "plug-in vs real sample"}
    out['spaces']=list(spaces)
    for sp in spaces:
        out.update(aggregate(rows, f"{sp}_"))
    if mode == "posterior":
        out["bc_paired"] = float(np.mean([r["bc_paired"] for r in rows]))
    else:
        out["bc_energy"] = float(np.mean([r["bc_energy"] for r in rows]))
        out["richness_rmse"] = float(np.sqrt(np.mean([r["rich_sq"] for r in rows])))
    if mode == "prior":
        for ref in ("train", "shuffled"):
            for sp in spaces:out.update(aggregate(rows,f'ref_{ref}_{sp}_'))
    return out, rows


def out_path(run_dir: Path, tag: str) -> Path:
    return run_dir / f"metrics_covd_{tag}.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=1)
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--mode", default="prior", choices=["prior", "posterior"])
    ap.add_argument("--tail-temp", type=float, default=1.0)
    ap.add_argument("--tail-cutoff", type=float, default=1e-3)
    ap.add_argument("--sampling", default="stochastic")
    ap.add_argument("--family", default="")
    ap.add_argument("--tag", default="prior")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("covd")
    if a.manifest:
        rows = list(csv.DictReader(a.manifest.open(), delimiter="\t"))
        # contiguous chunks of rows sorted by group, so a task loads few bundles
        rows.sort(key=lambda r: (r.get("group", ""), r["run_dir"], r["tag"]))
        rows = [rows[i] for i in np.array_split(np.arange(len(rows)), a.n_tasks)[a.task]]
    else:
        rows = [dict(run_dir=str(a.run_dir), mode=a.mode, tail_temp=a.tail_temp,
                     tail_cutoff=a.tail_cutoff, sampling=a.sampling, family=a.family, tag=a.tag)]
    cache, failed = OrderedDict(), 0
    for r in rows:
        run = ROOT / r["run_dir"] if not Path(r["run_dir"]).is_absolute() else Path(r["run_dir"])
        path = out_path(run, r["tag"])
        if path.exists() and not a.overwrite:
            try:
                if json.loads(path.read_text()).get("measure") == MEASURE:
                    continue
            except json.JSONDecodeError:
                pass
        if not (run / "best_model.pt").exists():
            log.info(f"skip {run}: not trained"); continue
        try:
            res, per = score(run, r["mode"], float(r["tail_temp"]), float(r["tail_cutoff"]),
                             r["sampling"], r["family"], cache, log)
        except Exception as e:                           # keep the chunk going
            failed += 1; log.exception(f"FAILED {run} {r['tag']}: {e}"); continue
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=2) + "\n"); tmp.replace(path)
        with path.with_suffix(".csv").open("w") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader(); w.writerows(per)
        log.info(f"ok {run} {r['tag']} clr_rel_off={res['clr_rel_off']:.3f}")
    log.info(f"done: {len(rows)} rows, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

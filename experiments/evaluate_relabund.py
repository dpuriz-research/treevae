#!/usr/bin/env python
"""Score held-out runs against the REAL RELATIVE ABUNDANCES, not resampled reads.

evaluate_paper_metrics.py compares count-derived proportions on both sides: the
real test rows are the multinomial draws at the run's own count_depth, and the
generated rows are multinomial draws at that depth too. So a run trained at 1k
reads is scored against 1k-read data, and one at 1M against 1M-read data --
every depth arm has a different target, and low depths win partly because the
rare-taxon tail is erased from both sides.

Here both sides are depth-free:
  real      = bundle["dataset"].props, the cohort's relative abundances over the
              K taxa (the input to sample_counts, identical for every depth arm)
  generated = the model's probability vector p, BEFORE the count draw
so every arm of a cell is scored against the same target.

Per study (test rows, >= --min-batch-n), then an equal-weight mean, as in the
thesis scorers:
  prior_bc     energy Bray-Curtis, real props vs max(N_b, 200) prior draws of p
  prior_cov    ||off(S(real) - S(gen))||_F, ddof=1 covariances of proportions
  prior_mean_l1  L1 distance between the mean real and mean generated composition
  post_bc      mean paired Bray-Curtis, each real row vs M posterior draws of p
               (the encoder reads the run's own count data, as in training)

Richness is not reported: p is strictly positive for most families, so its
richness is K regardless of the model.

    ./experiments/py.sh experiments/evaluate_relabund.py \
        --manifest experiments/depth_lo_runs.tsv --shard 0/8 --out-csv <csv>
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import treevae.model as tv_model  # noqa: E402
import treevae.pln as tv_pln  # noqa: E402
from treevae import build_model, bundle_signature, load_bundle  # noqa: E402
from treevae.holdout import eval_mask, eval_view  # noqa: E402
from evaluate_paper_metrics import bray_curtis, energy_distance  # noqa: E402

RNG_SEED = 0
MEASURE = "relabund_v1"


@contextlib.contextmanager
def props_not_counts():
    """Make reconstruct_predictive return the decoded p instead of counts.

    It ends in ``emit_counts(self, props, d).view(n_rep, n, -1)``; returning
    props there gives (n_rep, n, K) probabilities with the posterior draw path
    (including LN/LTN's residual posterior and PLN-Tree's chain) untouched.
    """
    saved = (tv_model.emit_counts, tv_pln.emit_counts)
    tv_model.emit_counts = tv_pln.emit_counts = lambda model, props, depth: props
    try:
        yield
    finally:
        tv_model.emit_counts, tv_pln.emit_counts = saved


def offdiag_frob(a: np.ndarray, b: np.ndarray) -> float:
    d = np.cov(a, rowvar=False, ddof=1) - np.cov(b, rowvar=False, ddof=1)
    np.fill_diagonal(d, 0.0)
    return float(np.sqrt((d ** 2).sum()))


def renorm(p: torch.Tensor) -> np.ndarray:
    p = p.double().clamp_min(0)
    return (p / p.sum(-1, keepdim=True).clamp_min(1e-300)).numpy()


@torch.no_grad()
def score_run(run_dir: Path, cache: dict, args) -> dict:
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sig = bundle_signature(cfg)
    if sig not in cache:
        cache.clear()                      # shards are bundle-ordered: keep one
        cache[sig] = load_bundle(cfg, ROOT)
    bundle = cache[sig]
    model_bundle, test_idx = eval_view(ckpt, bundle)
    if test_idx is None:
        raise ValueError(f"{run_dir}: no holdout split; this scorer is test-only")
    rows = eval_mask(len(bundle["dataset"].b_n), test_idx)
    model = build_model(ckpt, model_bundle, device="cpu")
    model.eval()
    torch.manual_seed(RNG_SEED)
    rng = np.random.default_rng(RNG_SEED)

    props_all = bundle["dataset"].props
    counts_all = bundle["dataset"].counts
    s_all = bundle["dataset"].b_n
    s_np = s_all.numpy()
    n_test = np.bincount(s_np[rows])
    batches = [b for b in range(len(n_test)) if n_test[b] >= args.min_batch_n]

    out = {k: [] for k in ("prior_bc", "prior_cov", "prior_mean_l1", "post_bc")}
    for b in batches:
        idx = np.flatnonzero((s_np == b) & rows)
        real = renorm(props_all[idx])
        gen = renorm(model.generate(batch_id=b, n=max(len(idx), args.gen_floor),
                                    mode="prior"))
        out["prior_bc"].append(energy_distance(real, gen, bray_curtis,
                                               args.cap_per_batch, rng))
        out["prior_cov"].append(offdiag_frob(real, gen))
        out["prior_mean_l1"].append(float(np.abs(real.mean(0) - gen.mean(0)).sum()))

        pidx = idx if len(idx) <= args.cap_per_batch else rng.choice(
            idx, args.cap_per_batch, replace=False)
        with props_not_counts():
            rep = model.reconstruct_predictive(counts_all[pidx], s_all[pidx],
                                               n_rep=args.m_draws, cov_free=False)
        rep = renorm(rep)                                   # (M, n, K)
        real_p = renorm(props_all[pidx])
        bc = np.stack([bray_curtis(real_p[i:i + 1], rep[:, i]).ravel()
                       for i in range(len(pidx))]).mean(-1)
        out["post_bc"].append(float(bc.mean()))

    res = {k: float(np.mean(v)) for k, v in out.items()}
    res.update(n_batches_scored=len(batches), n_test_rows=int(rows.sum()),
               count_depth=str(cfg.get("count_depth")), measure=MEASURE)
    return res


def read_manifest(path: str) -> list[dict]:
    with open(path) as f:
        lines = [l for l in f if not l.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", action="append", required=True)
    p.add_argument("--name-regex", default="", help="keep run_dirs matching this")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--out-csv", required=True)
    p.add_argument("--m-draws", type=int, default=10)
    p.add_argument("--gen-floor", type=int, default=200)
    p.add_argument("--cap-per-batch", type=int, default=500)
    p.add_argument("--min-batch-n", type=int, default=15)
    args = p.parse_args()

    import re
    rx = re.compile(args.name_regex) if args.name_regex else None
    runs = [r for m in args.manifest for r in read_manifest(m)
            if rx is None or rx.search(r["run_dir"])]
    # Bundle-ordered, then dealt round-robin by bundle so a shard rarely
    # rebuilds one; cost per bundle is roughly even here.
    runs.sort(key=lambda r: (r["bundle"], r["run_dir"]))
    bundles = sorted({r["bundle"] for r in runs})
    i, n = map(int, args.shard.split("/"))
    mine = {bd for j, bd in enumerate(bundles) if j % n == i}
    runs = [r for r in runs if r["bundle"] in mine]

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out) as f:
            done = {r["run_dir"] for r in csv.DictReader(f)}
    cols = ["run_dir", "source_run_dir", "arm", "seed", "count_depth",
            "prior_bc", "prior_cov", "prior_mean_l1", "post_bc",
            "n_batches_scored", "n_test_rows", "measure", "m_draws", "error"]
    new = not out.exists()
    cache: dict = {}
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in runs:
            rd = ROOT / r["run_dir"]
            if r["run_dir"] in done:
                continue
            if not (rd / "best_model.pt").exists():
                print(f"not trained: {r['run_dir']}", flush=True)
                continue
            row = {"run_dir": r["run_dir"], "source_run_dir": r.get("source_run_dir"),
                   "arm": r.get("arm"), "seed": r.get("seed"), "m_draws": args.m_draws}
            try:
                row.update(score_run(rd, cache, args))
            except Exception as e:                     # record, keep going
                row["error"] = f"{type(e).__name__}: {e}"[:300]
            w.writerow(row)
            f.flush()
            print(f"{r['run_dir']}  prior_bc={row.get('prior_bc')}  "
                  f"post_bc={row.get('post_bc')}  {row.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()

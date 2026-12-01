#!/usr/bin/env python
"""Kernel two-sample fidelity: unbiased Gaussian-kernel MMD^2 between real and
generated compositions, per study, for prior generation and posterior
reconstruction.

A Gaussian kernel is characteristic, so MMD^2 = 0 iff the two distributions
are equal -- it sees the JOINT distribution, dependence between taxa
included, where Bray--Curtis and richness summarise it and the off-diagonal
covariance distance sees only linear, pairwise dependence. It is the same
two-sample statistic as the thesis's prior Bray--Curtis energy statistic D_b,
with -d(.,.) replaced by k(x, y) = exp(-gamma ||x - y||^2):

    MMD2_b = 1/(n(n-1)) sum_{i!=j} k(y_i, y_j) + 1/(m(m-1)) sum_{i!=j} k(yt_i, yt_j)
             - 2/(nm) sum_{i,j} k(y_i, yt_j)

UNBIASED (U-statistic), so a perfect model scores ~0 and a value can be
slightly negative -- no floor is needed, unlike the plug-in covariance
distance. Averaged with equal weight over the batches with >= min_batch_n
samples, exactly as Bray--Curtis, richness and the covariance distance are.

Samples are the covariance scorer's (evaluate_cov_frobenius.posterior_draws /
prior_draws): the posterior side is measure 1's own reconstructions, all M per
real row pooled; the prior side is max(N_b, gen_floor) prior draws. Each side
is subsampled to --mmd-cap rows per batch for the O(n^2) kernel sums.

Bandwidth: ONE gamma per bundle and space, 1/median of the squared pairwise
distances among (up to 2000) real compositions of the scored batches -- the
real data alone, so every model on a cohort is scored in the same RKHS (the
same rule as treevae.eval_metrics.per_batch_mmd2's shared gamma).

Computed in two spaces, both stored: CLR (``_clr``, zeros clipped at
treevae.eval_metrics.CLR_EPS = 1e-6, the project's MMD^2 / h^2 convention) and
proportions (``_prop``). The thesis table shows one; switching needs no rerun.

Held-out runs (cfg["holdout"]) are scored on their TEST rows only, like the
other scorers -- the real sample of every batch AND the bandwidth's real rows
are test rows -- and write metrics_mmd_test[_T<t>_c<c>].json.

    <run>/metrics_mmd.json, <run>/metrics_mmd_per_batch.csv
    outputs/_mmd/metrics_mmd_scoreboard_shard<i>of<n>.csv, metrics_mmd_all.csv

Usage:
    python experiments/evaluate_mmd.py --manifest experiments/thesis_runs.tsv
    python experiments/evaluate_mmd.py --manifest experiments/thesis_runs.tsv \\
        --tags temp_T0.3_c0.001 --tail-temp 0.3 --tail-cutoff 0.001
    python experiments/evaluate_mmd.py --run-dir outputs/sec331/combined4/combined4_dm_uzmhattn
    python experiments/evaluate_mmd.py --manifest experiments/thesis_runs.tsv --collect
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_cov_frobenius as ecf  # noqa: E402
from evaluate_paper_metrics import RNG_SEED  # noqa: E402
from treevae.eval_metrics import CLR_EPS, _median_gamma, _sq_dists, clr  # noqa: E402
from treevae.logging_utils import log_context, setup_logging  # noqa: E402

DEFAULT_OUT_DIR = "outputs/_mmd"

#: Stamped into every JSON; a file without it is rescored and ignored by the
#: renderers. table_metrics.MMD_MEASURE must carry the same string.
MMD_MEASURE = "rbf_mmd2_unbiased"

SPACES = {"clr": lambda P: clr(P, eps=CLR_EPS), "prop": lambda P: P}

#: Real rows used for the median-heuristic bandwidth (it is O(n^2)).
GAMMA_ROWS = 2000


def mmd2_unbiased(X: np.ndarray, Y: np.ndarray, gamma: float) -> float:
    """Unbiased RBF MMD^2: the within-sample sums exclude i == j."""
    n, m = len(X), len(Y)
    if n < 2 or m < 2:
        return float("nan")
    kxx = np.exp(-gamma * _sq_dists(X, X))
    kyy = np.exp(-gamma * _sq_dists(Y, Y))
    kxy = np.exp(-gamma * _sq_dists(X, Y))
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
                 + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                 - 2.0 * kxy.mean())


def bandwidths(bundle, batches, rows=None) -> dict[str, float]:
    """One gamma per space from the REAL data of the scored batches only (and,
    for a held-out run, of its test rows only: every model at one split seed
    shares them, so it is still one RKHS per cohort and seed)."""
    counts, s = bundle["dataset"].counts, bundle["dataset"].b_n.numpy()
    scored = np.isin(s, batches) if rows is None else np.isin(s, batches) & rows
    keep = np.flatnonzero(scored)
    rng = np.random.default_rng(RNG_SEED)
    if len(keep) > GAMMA_ROWS:
        keep = np.sort(rng.choice(keep, GAMMA_ROWS, replace=False))
    real = ecf._props(counts[keep])
    return {sp: float(_median_gamma(np.asarray(f(real), dtype=np.float64)))
            for sp, f in SPACES.items()}


def _cap(X: np.ndarray, cap: int, rng) -> np.ndarray:
    return X[rng.choice(len(X), cap, replace=False)] if len(X) > cap else X


def batch_terms(real, gen, gammas, cap, rng) -> dict:
    real, gen = _cap(real, cap, rng), _cap(gen, cap, rng)
    out = {"n_real": len(real), "n_gen": len(gen)}
    for sp, f in SPACES.items():
        out[f"mmd2_{sp}"] = mmd2_unbiased(np.asarray(f(real), dtype=np.float64),
                                          np.asarray(f(gen), dtype=np.float64),
                                          gammas[sp])
    return out


def score_run(run_dir: Path, cache: OrderedDict, args, log):
    loaded = ecf.load_run(run_dir, cache, args, log)
    if loaded is None:
        return None
    model, bundle, batches, model_type, cfg, eval_rows = loaded
    gammas = bandwidths(bundle, batches, eval_rows)
    rows = []
    rng = np.random.default_rng(RNG_SEED + 1)        # subsampling only
    for b, real, rep in ecf.posterior_draws(model, bundle, batches, args.m_draws,
                                            args.cap_per_batch, eval_rows):
        rows.append({"mode": "posterior", "batch": b,
                     **batch_terms(real, rep.reshape(-1, rep.shape[-1]), gammas,
                                   args.mmd_cap, rng)})
    rng = np.random.default_rng(RNG_SEED + 2)
    for b, real, gen in ecf.prior_draws(model, bundle, batches, args.gen_floor,
                                        eval_rows):
        rows.append({"mode": "prior", "batch": b,
                     **batch_terms(real, gen, gammas, args.mmd_cap, rng)})
    df = pd.DataFrame(rows)
    summary = {}
    for mode, prefix in (("posterior", "gt"), ("prior", "gen")):
        sub = df[df["mode"] == mode]
        for sp in SPACES:
            summary[f"{prefix}_mmd2_{sp}"] = float(sub[f"mmd2_{sp}"].mean())
    result = {"run_name": run_dir.name, "run_dir": ecf.rel(run_dir),
              "model": model_type, "loss_mode": cfg.get("loss_mode"),
              "K": int(bundle["K"]), "n_batches_scored": len(batches),
              "eval_seed": RNG_SEED, "m_draws": args.m_draws,
              "gen_floor": args.gen_floor, "cap_per_batch": args.cap_per_batch,
              "mmd_cap": args.mmd_cap, "min_batch_n": args.min_batch_n,
              "clr_eps": CLR_EPS, "mmd_measure": MMD_MEASURE,
              **{f"gamma_{sp}": g for sp, g in gammas.items()},
              "tail_temp": float(args.tail_temp),
              "tail_cutoff": float(args.tail_cutoff),
              **ecf.holdout_fields(cfg, eval_rows), **summary}
    return result, rows


def current_score(path: Path) -> dict | None:
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    return row if row.get("mmd_measure") == MMD_MEASURE else None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="TSV from experiments/thesis_runs.py")
    src.add_argument("--run-dir", help="score one run directory")
    p.add_argument("--tags", default="",
                   help="comma-separated manifest tags; a run is scored if it "
                        "carries any. Default: every non-temperature tag.")
    p.add_argument("--shard", default=None, metavar="i/n")
    p.add_argument("--collect", action="store_true",
                   help="score nothing: gather current metrics_mmd JSONs into one CSV")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--m-draws", type=int, default=30)
    p.add_argument("--gen-floor", type=int, default=200)
    p.add_argument("--cap-per-batch", type=int, default=500,
                   help="measure 1's real-row cap; keeps the posterior draws identical")
    p.add_argument("--mmd-cap", type=int, default=500,
                   help="rows per side per batch fed to the kernel sums")
    p.add_argument("--min-batch-n", type=int, default=20)
    p.add_argument("--tail-temp", type=float, default=1.0)
    p.add_argument("--tail-cutoff", type=float, default=1e-3)
    p.add_argument("--require-holdout", action="store_true",
                   help="refuse any run without a holdout split (test rows only)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    log, _ = setup_logging("evaluate_mmd")
    log_context(log, args=vars(args))
    sfx = (("_test" if args.require_holdout else "")
           + ecf.suffix(args.tail_temp, args.tail_cutoff))

    if args.run_dir:
        df = pd.DataFrame({"run_dir": [ecf.rel(args.run_dir)], "bundle": ["?"],
                           "tags": [""]})
    else:
        df = ecf.select(ecf.read_manifest(ROOT / args.manifest), args.tags)
        ecf.check_tail_matches_tags(args.tags, args.tail_temp, args.tail_cutoff)

    if args.collect:
        rows, missing = [], []
        for run_dir, tags in zip(df["run_dir"], df["tags"]):
            rsfx = ecf.run_suffix(ROOT / run_dir, args.tail_temp, args.tail_cutoff)
            row = current_score(ROOT / run_dir / f"metrics_mmd{rsfx}.json")
            if row is None:
                missing.append(run_dir)
            else:
                rows.append({**row, "tags": tags})
        out = ROOT / args.out_dir / f"metrics_mmd_all{sfx}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            pd.DataFrame(rows).to_csv(out, index=False)
            log.info(f"wrote {ecf.rel(out)}  ({len(rows)} runs)")
        log.info(f"{len(rows)}/{len(df)} selected runs scored, {len(missing)} missing")
        for r in missing:
            log.info(f"  missing {r}")
        return

    shard_tag = ""
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard {args.shard}: need 0 <= i < n")
        df = ecf.balanced_shard(df, i, n)
        shard_tag = f"_shard{i}of{n}"
    else:
        df = df.sort_values(["bundle", "run_dir"])
    run_dirs = [ROOT / r for r in df["run_dir"]]
    log.info(f"{len(run_dirs)} runs to score")

    cache: OrderedDict = OrderedDict()
    results, skipped, failed, untrained = [], [], [], []
    for i, rd in enumerate(run_dirs):
        rsfx = ecf.run_suffix(rd, args.tail_temp, args.tail_cutoff)
        out_json = rd / f"metrics_mmd{rsfx}.json"
        existing = None if args.overwrite else current_score(out_json)
        if existing is not None:
            results.append(existing); continue
        # Not trained yet (e.g. still running or timed out): leave it for a later
        # pass instead of logging a FAILED traceback and failing the shard.
        if not (rd / "best_model.pt").exists():
            untrained.append(rd.name); continue
        try:
            got = score_run(rd, cache, args, log)
        except Exception as e:
            log.exception(f"[{i}/{len(run_dirs)}] FAILED {rd.name}: {e}")
            failed.append((ecf.rel(rd), str(e))); continue
        if got is None:
            skipped.append(rd.name); continue
        result, rows = got
        pd.DataFrame(rows).to_csv(rd / f"metrics_mmd_per_batch{rsfx}.csv", index=False)
        out_json.write_text(json.dumps(result, indent=2))
        results.append(result)
        log.info(f"[{i}/{len(run_dirs)}] {rd.name}  "
                 f"gen_mmd2_clr={result['gen_mmd2_clr']:.5f} gt_mmd2_clr={result['gt_mmd2_clr']:.5f}  "
                 f"gen_mmd2_prop={result['gen_mmd2_prop']:.5f} gt_mmd2_prop={result['gt_mmd2_prop']:.5f}")

    if results:
        out_csv = ROOT / args.out_dir / f"metrics_mmd_scoreboard{sfx}{shard_tag}.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).to_csv(out_csv, index=False)
        log.info(f"wrote {ecf.rel(out_csv)}  ({len(results)} rows)")
    log.info(f"done: {len(results)} scored, {len(skipped)} skipped, {len(failed)} failed")
    if untrained:
        log.info(f"{len(untrained)} not trained yet (no best_model.pt), left for a later "
                 f"pass: {', '.join(untrained[:10])}{' ...' if len(untrained) > 10 else ''}")
    for name, e in failed:
        log.info(f"  FAILED {name}: {e}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Covariance fidelity: Frobenius distance between the OFF-DIAGONAL parts of
the real and generated taxon covariance matrices, for prior generation and
posterior reconstruction.

A fourth measure next to evaluate_paper_metrics.py's three, scored on existing
checkpoints (inference only). It writes its OWN files, so no metrics_paper.json
is ever touched:

    <run>/metrics_cov.json               equal-batch summary
    <run>/metrics_cov_per_batch.csv      every batch's terms, both modes
    (_T<t>_c<c> appended under a tail temperature, as metrics_paper does)

For batch b, with S(.) the unbiased (ddof=1) sample covariance of the
proportions y = x / sum_k x_k over K taxa, and off(A) = A with its diagonal
set to zero:

    PRIOR (generation)       F_b = || off( S(Y_b) - S(Ytilde_b) ) ||_F
        Y_b      every real composition in batch b
        Ytilde_b max(N_b, gen_floor) prior draws, model.generate(b, mode="prior")
    POSTERIOR (reconstruction)  F_b = || off( S(Y_b) - S(Yhat_b) ) ||_F
        Y_b      the real rows measure 1 uses (<= cap_per_batch per batch)
        Yhat_b   all M reconstructions of those rows, pooled (M*N_b rows):
                 the batch's posterior-predictive distribution

    gen_cov_offdiag = (1/B) sum_b F_b^prior,  gt_cov_offdiag = (1/B) sum_b F_b^post

over the batches with >= min_batch_n samples: the SAME equal-weight average
and the same batches as Bray-Curtis and richness. Only the off-diagonal
entries count, so this asks how taxa CO-vary and leaves each taxon's own
variance to the other measures. ``_rel`` divides F_b by ||off(S(Y_b))||_F
before averaging: scale-free, so it can be read across cohorts.

(Changed 2026-10-17: this measure used to be the FULL-matrix distance, on
proportions and on CLR. Every JSON now records ``cov_measure``; a file
without the current value is rescored, never reused, and the table renderers
ignore it -- see table_metrics.with_cov.)

THE PRIOR NUMBER HAS A NOISE FLOOR, the posterior one effectively does not.
A plug-in Frobenius distance between two finite samples is positive even when
the distributions are identical. For the off-diagonal entries,
E||off(S_n - Sigma)||_F^2 ~ (E[sum_{j!=k} c_j^2 c_k^2] - ||off(Sigma)||_F^2)/n
with c = y - mu. ``gen_cov_offdiag_floor`` is that floor for a PERFECT
generator at this protocol's sample sizes, estimated from the real batch alone,

    floor_b = sqrt( (1/N_b + 1/M_b) * ( mean_n sum_{j!=k} c_nj^2 c_nk^2
                                        - ||off(S(Y_b))||_F^2 ) ),

so it is model-independent (one value per cohort, like `chance` for the batch
probes) and the prior F should be read against it, not against 0. With equal
batch weights the smallest studies (N_b near 20) contribute the largest
floors. Posterior reconstructions are PAIRED with the real rows, so a
faithful reconstruction tracks S(Y_b) itself and that sampling noise largely
cancels; no floor is reported for it.

Draws. The posterior phase seeds torch and numpy exactly as score_run() does
and consumes both streams exactly as measure 1 does, so on the same platform
it re-creates measure 1's real subsample AND its reconstructions -- gt_cov_* is
computed on the very draws behind gt_bray_curtis. The prior phase re-seeds
torch before its first draw; measure 2's own draws cannot be replayed without
also refitting the posterior h^2 model (run_rdr consumes the torch stream in
between), so these are fresh draws under the identical protocol.

Held-out runs (cfg["holdout"]) are scored on their TEST rows only, exactly as
evaluate_paper_metrics.py scores them: Y_b is the batch's test rows, the floor
is computed from them, and the files are metrics_cov_test[_T<t>_c<c>].json.

Usage:
    python experiments/evaluate_cov_frobenius.py --manifest experiments/thesis_runs.tsv
    python experiments/evaluate_cov_frobenius.py --manifest experiments/thesis_runs.tsv \\
        --tags temp_T0.3_c0.001 --tail-temp 0.3 --tail-cutoff 0.001
    python experiments/evaluate_cov_frobenius.py --run-dir outputs/sec331/combined4/combined4_dm_uzmhattn
    python experiments/evaluate_cov_frobenius.py --manifest experiments/thesis_runs.tsv --collect
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_paper_metrics import (ACTIVE_MODEL_TYPES, RDR_CAP_PER_BATCH,  # noqa: E402
                                    RNG_SEED, _is_holdout_run)
from treevae import build_model, bundle_signature, load_bundle  # noqa: E402
from treevae.holdout import eval_mask, eval_view  # noqa: E402
from treevae.logging_utils import log_context, setup_logging  # noqa: E402

DEFAULT_OUT_DIR = "outputs/_cov_frobenius"

#: Relative per-run cost by cohort, used only to balance shards. Rough: the
#: sec331_100k temperature-scoring logs show ~2-4 min per hmc_qc run (322
#: batches) under the full paper scorer, against seconds for combined4.
SHARD_COST = {"hmc_qc": 8.0, "disease_nonnewborn": 2.0,
              "healthy_nonnewborn": 2.0, "combined10": 1.5}

#: Bundles held at once. Shards are bundle-ordered, so 2 suffices, and it
#: bounds memory on a shard that crosses several HMC bundles (up to 8 per shard).
BUNDLE_CACHE_SIZE = 2

#: Stamped into every JSON. A score file without this exact value was computed
#: under an earlier definition and is rescored (and ignored by the renderers);
#: table_metrics.COV_MEASURE must carry the same string.
COV_MEASURE = "offdiag_frobenius_proportions"


# ── the statistic ────────────────────────────────────────────────────────────

def _centred_cov(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xc = X - X.mean(0, keepdims=True)
    return Xc.T @ Xc / (len(X) - 1), Xc


def offdiag_fro(A: np.ndarray) -> float:
    """Frobenius norm of A with its diagonal set to zero."""
    A = np.array(A, dtype=np.float64, copy=True)
    np.fill_diagonal(A, 0.0)
    return float(np.linalg.norm(A))


def cov_terms(real: np.ndarray, gen: np.ndarray, floor: bool) -> dict:
    """One batch's off-diagonal covariance terms on proportions."""
    out = {"n_real": len(real), "n_gen": len(gen)}
    S_r, Rc = _centred_cov(np.asarray(real, dtype=np.float64))
    S_g, _ = _centred_cov(np.asarray(gen, dtype=np.float64))
    d = offdiag_fro(S_r - S_g)
    norm_r = offdiag_fro(S_r)
    out["offdiag"] = d
    out["offdiag_rel"] = d / norm_r
    out["real_offdiag_norm"] = norm_r
    if floor:
        sq = Rc ** 2
        # sum_{j != k} c_j^2 c_k^2 = (sum_j c_j^2)^2 - sum_j c_j^4, per row
        m4_off = float(((sq.sum(1) ** 2) - (sq ** 2).sum(1)).mean())
        kappa = max(m4_off - norm_r ** 2, 0.0)
        fl = float(np.sqrt(kappa * (1.0 / len(real) + 1.0 / len(gen))))
        out["offdiag_floor"] = fl
        out["offdiag_floor_rel"] = fl / norm_r
    return out


def _props(counts: torch.Tensor) -> np.ndarray:
    return (counts / counts.sum(-1, keepdim=True)).numpy()


# ── the two draw types ───────────────────────────────────────────────────────

@torch.no_grad()
def posterior_draws(model, bundle, batches, m_draws: int, cap_per_batch: int,
                    rows=None):
    """Yield (batch, real, reconstructions) exactly as measure 1 draws them:
    reconstruct_predictive(cov_free=False), M per real row, the real rows
    subsampled to cap_per_batch. ``reconstructions`` is (M, n, K) proportions.
    Shared with evaluate_mmd.py so both measures see the same samples.
    ``rows``: boolean mask of the real rows to use (None = all), as measure 1."""
    torch.manual_seed(RNG_SEED)
    rng = np.random.default_rng(RNG_SEED)
    counts_all, s_all = bundle["dataset"].counts, bundle["dataset"].b_n
    s_np = s_all.numpy()
    keep = eval_mask(len(s_np), None) if rows is None else rows
    for b in batches:
        idx = np.flatnonzero((s_np == b) & keep)
        if len(idx) > cap_per_batch:
            idx = rng.choice(idx, cap_per_batch, replace=False)
        counts_b, s_b = counts_all[idx], s_all[idx]
        real = _props(counts_b)
        rep = model.reconstruct_predictive(counts_b, s_b, n_rep=m_draws,
                                           cov_free=False)        # (M, n, K)
        rep = _props(rep)
        # Measure 1 draws its h^2 subsample here; consume the same numpy draw
        # so every later batch's real subsample matches its rows exactly.
        n_h2 = min(len(idx), RDR_CAP_PER_BATCH)
        if len(idx) > n_h2:
            rng.choice(len(idx), n_h2, replace=False)
        yield int(b), real, rep


@torch.no_grad()
def prior_draws(model, bundle, batches, gen_floor: int, rows=None):
    """Yield (batch, real, generated): every real row vs max(N_b, gen_floor)
    prior draws, measure 2's protocol. Shared with evaluate_mmd.py."""
    torch.manual_seed(RNG_SEED)
    counts_all, s_np = bundle["dataset"].counts, bundle["dataset"].b_n.numpy()
    keep = eval_mask(len(s_np), None) if rows is None else rows
    for b in batches:
        idx = np.flatnonzero((s_np == b) & keep)
        real = _props(counts_all[idx])
        _, gen_counts = model.generate(batch_id=b, n=max(len(idx), gen_floor),
                                       mode="prior", return_counts=True)
        yield int(b), real, _props(gen_counts)


def posterior_terms(model, bundle, batches, m_draws: int, cap_per_batch: int,
                    rows=None) -> list[dict]:
    return [{"mode": "posterior", "batch": b,
             **cov_terms(real, rep.reshape(-1, rep.shape[-1]), floor=False)}
            for b, real, rep in posterior_draws(model, bundle, batches, m_draws,
                                                cap_per_batch, rows)]


def prior_terms(model, bundle, batches, gen_floor: int, rows=None) -> list[dict]:
    return [{"mode": "prior", "batch": b, **cov_terms(real, gen, floor=True)}
            for b, real, gen in prior_draws(model, bundle, batches, gen_floor, rows)]


def summarise(rows: list[dict]) -> dict:
    """Equal-weight mean over batches of every term, prefixed gt_/gen_."""
    df = pd.DataFrame(rows)
    out = {}
    for mode, prefix in (("posterior", "gt"), ("prior", "gen")):
        sub = df[df["mode"] == mode]
        for col in sub.columns:
            if col.startswith("offdiag") and sub[col].notna().any():
                out[f"{prefix}_cov_{col}"] = float(sub[col].mean())
        # The thesis defines a ratio of sums, rather than a mean of ratios.
        denominator = float(sub["real_offdiag_norm"].sum())
        if denominator > 0:
            out[f"{prefix}_cov_offdiag_normalized"] = float(sub["offdiag"].sum()) / denominator
            if "offdiag_floor" in sub and sub["offdiag_floor"].notna().any():
                out[f"{prefix}_cov_offdiag_floor_normalized"] = float(sub["offdiag_floor"].sum()) / denominator
    return out


# ── run selection ────────────────────────────────────────────────────────────

def read_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)
    df["tag_set"] = df["tags"].str.split(",").apply(set)
    return df


def select(df: pd.DataFrame, tags: str) -> pd.DataFrame:
    """Runs carrying ANY requested tag. Default: every non-temperature tag."""
    if tags:
        want = {t.strip() for t in tags.split(",") if t.strip()}
        unknown = want - set().union(*df["tag_set"])
        if unknown:
            raise SystemExit(f"--tags: not in the manifest: {sorted(unknown)}")
        keep = df["tag_set"].apply(lambda s: bool(s & want))
    else:
        keep = df["tag_set"].apply(lambda s: any(not t.startswith("temp_") for t in s))
    return df[keep]


def check_tail_matches_tags(tags: str, temp: float, cutoff: float) -> None:
    """A temp_* tag names the setting its tables show; refuse to score those
    runs at any other setting and write files under a mismatched name."""
    if not tags and temp != 1.0:
        raise SystemExit("a tail-temperature arm needs --tags temp_T<t>_c<c>")
    for t in (x.strip() for x in tags.split(",") if x.strip()):
        m = re.fullmatch(r"temp_T([\d.]+)_c([\d.e-]+)", t)
        if m and (float(m[1]), float(m[2])) != (temp, cutoff):
            raise SystemExit(f"--tags {t} needs --tail-temp {m[1]} --tail-cutoff {m[2]}")
        if not m and temp != 1.0:
            raise SystemExit(f"--tags {t} is a T=1 table; drop --tail-temp {temp}")


def balanced_shard(df: pd.DataFrame, i: int, n: int) -> pd.DataFrame:
    """Contiguous slice i of n, bundle-ordered, cut at equal cumulative COST.
    Contiguous so a shard loads each bundle once; cost-balanced because the
    bundle order clusters every hmc_qc run together."""
    df = df.sort_values(["bundle", "run_dir"]).reset_index(drop=True)
    cost = df["run_dir"].map(lambda r: SHARD_COST.get(Path(r).parent.name, 1.0))
    mid = cost.cumsum() - cost / 2
    which = np.minimum((mid / cost.sum() * n).astype(int), n - 1)
    return df[which == i]


def rel(path: Path) -> str:
    """Repo-relative when possible (manifest form), else absolute."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def suffix(temp: float, cutoff: float) -> str:
    return "" if temp == 1.0 else f"_T{temp:g}_c{cutoff:g}"


def run_suffix(run_dir: Path, temp: float, cutoff: float) -> str:
    """A held-out run's score files carry _test before the tail tag."""
    return ("_test" if _is_holdout_run(Path(run_dir)) else "") + suffix(temp, cutoff)


# ── driver ───────────────────────────────────────────────────────────────────

def load_run(run_dir: Path, cache: OrderedDict, args, log):
    """(model, bundle, batches, model_type, cfg, rows) for one run, or None to
    skip. Shared with evaluate_mmd.py. ``args`` needs tail_temp, tail_cutoff,
    min_batch_n and require_holdout. ``rows`` is the boolean mask of the real
    rows to score: a holdout run's test rows, else None (every row)."""
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model_type = ckpt.get("model_type", ckpt["config"].get("model", "tree"))
    if model_type not in ACTIVE_MODEL_TYPES:
        log.info(f"skip {run_dir.name}: model_type={model_type!r} has no u/z posterior")
        return None
    cfg = ckpt["config"]
    sig = bundle_signature(cfg)
    if sig in cache:
        cache.move_to_end(sig)
    else:
        log.info(f"building bundle for {run_dir.name} (cache miss)")
        while len(cache) >= BUNDLE_CACHE_SIZE:
            cache.popitem(last=False)
        cache[sig] = load_bundle(cfg, ROOT)
    bundle = cache[sig]
    model_bundle, test_idx = eval_view(ckpt, bundle)
    if test_idx is None and getattr(args, "require_holdout", False):
        raise ValueError(f"{run_dir}: no holdout split in the checkpoint, and "
                         "--require-holdout scores test rows only")
    if (test_idx is not None) != _is_holdout_run(run_dir):
        raise ValueError(f"{run_dir}: holdout_split.json and the checkpoint disagree "
                         "about whether this run has a test split")
    rows = None if test_idx is None else eval_mask(len(bundle["dataset"].b_n), test_idx)
    model = build_model(ckpt, model_bundle, device="cpu")
    model.set_tail_temperature(args.tail_temp, args.tail_cutoff)
    model.eval()

    s_np = bundle["dataset"].b_n.numpy()
    n_per = np.bincount(s_np if rows is None else s_np[rows])
    batches = [b for b in range(len(n_per)) if n_per[b] >= args.min_batch_n]
    if not batches:
        log.info(f"skip {run_dir.name}: no batch has >= {args.min_batch_n} samples")
        return None
    return model, bundle, batches, model_type, cfg, rows


def holdout_fields(cfg: dict, rows) -> dict:
    """The provenance a held-out score adds (nothing for a full-cohort one)."""
    if rows is None:
        return {}
    hold = cfg["holdout"]
    return {"eval_split": "test", "holdout_test_frac": float(hold["test_frac"]),
            "holdout_seed": int(hold["seed"]),
            "train_seed": cfg.get("train_seed", cfg.get("seed")),
            "n_eval_rows": int(rows.sum())}


def score_run(run_dir: Path, cache: OrderedDict, args, log) -> tuple[dict, list] | None:
    loaded = load_run(run_dir, cache, args, log)
    if loaded is None:
        return None
    model, bundle, batches, model_type, cfg, eval_rows = loaded
    rows = (posterior_terms(model, bundle, batches, args.m_draws, args.cap_per_batch,
                            eval_rows)
            + prior_terms(model, bundle, batches, args.gen_floor, eval_rows))
    result = {"run_name": run_dir.name, "run_dir": rel(run_dir),
              "model": model_type, "loss_mode": cfg.get("loss_mode"),
              "K": int(bundle["K"]), "n_batches_scored": len(batches),
              # provenance: a score is comparable only with one carrying the
              # same values, as for metrics_paper.json
              "eval_seed": RNG_SEED, "m_draws": args.m_draws,
              "gen_floor": args.gen_floor, "cap_per_batch": args.cap_per_batch,
              "min_batch_n": args.min_batch_n, "cov_measure": COV_MEASURE,
              "tail_temp": float(args.tail_temp),
              "tail_cutoff": float(args.tail_cutoff),
              **holdout_fields(cfg, eval_rows),
              **summarise(rows)}
    return result, rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="TSV from experiments/thesis_runs.py")
    src.add_argument("--run-dir", help="score one run directory")
    p.add_argument("--tags", default="",
                   help="comma-separated manifest tags; a run is scored if it "
                        "carries any. Default: every non-temperature tag.")
    p.add_argument("--shard", default=None, metavar="i/n",
                   help="score only cost-balanced contiguous shard i of n")
    p.add_argument("--collect", action="store_true",
                   help="score nothing: gather the selected runs' existing "
                        "metrics_cov JSONs into one CSV and report what is missing")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                   help="where the scoreboard CSVs go (per-run files always "
                        "go in the run dir)")
    p.add_argument("--m-draws", type=int, default=30)
    p.add_argument("--gen-floor", type=int, default=200)
    p.add_argument("--cap-per-batch", type=int, default=500)
    p.add_argument("--min-batch-n", type=int, default=20)
    p.add_argument("--tail-temp", type=float, default=1.0)
    p.add_argument("--tail-cutoff", type=float, default=1e-3)
    p.add_argument("--require-holdout", action="store_true",
                   help="refuse any run without a holdout split (test rows only)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def current_score(path: Path) -> dict | None:
    """The JSON at ``path`` if it was computed under COV_MEASURE, else None."""
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    return row if row.get("cov_measure") == COV_MEASURE else None


def collect(df: pd.DataFrame, args, log) -> None:
    sfx = (("_test" if args.require_holdout else "")
           + suffix(args.tail_temp, args.tail_cutoff))
    rows, missing = [], []
    for run_dir, tags in zip(df["run_dir"], df["tags"]):
        row = current_score(ROOT / run_dir
                            / f"metrics_cov{run_suffix(ROOT / run_dir, args.tail_temp, args.tail_cutoff)}.json")
        if row is not None:
            rows.append({**row, "tags": tags})
        else:
            missing.append(run_dir)
    out = ROOT / args.out_dir / f"metrics_cov_all{sfx}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(out, index=False)
        log.info(f"wrote {rel(out)}  ({len(rows)} runs)")
    log.info(f"{len(rows)}/{len(df)} selected runs scored, {len(missing)} missing")
    for r in missing:
        log.info(f"  missing {r}")


def main():
    args = parse_args()
    log, _ = setup_logging("evaluate_cov_frobenius")
    log_context(log, args=vars(args))

    if args.run_dir:
        df = pd.DataFrame({"run_dir": [rel(args.run_dir)],
                           "bundle": ["?"], "tags": [""]})
    else:
        df = select(read_manifest(ROOT / args.manifest), args.tags)
        check_tail_matches_tags(args.tags, args.tail_temp, args.tail_cutoff)
    if args.collect:
        return collect(df, args, log)
    shard_tag = ""
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard {args.shard}: need 0 <= i < n")
        df = balanced_shard(df, i, n)
        shard_tag = f"_shard{i}of{n}"
    else:
        df = df.sort_values(["bundle", "run_dir"])
    run_dirs = [ROOT / r for r in df["run_dir"]]
    log.info(f"{len(run_dirs)} runs to score")

    sfx = (("_test" if args.require_holdout else "")
           + suffix(args.tail_temp, args.tail_cutoff))
    cache: OrderedDict = OrderedDict()
    results, skipped, failed, untrained = [], [], [], []
    for i, rd in enumerate(run_dirs):
        rsfx = run_suffix(rd, args.tail_temp, args.tail_cutoff)
        out_json = rd / f"metrics_cov{rsfx}.json"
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
            failed.append((rel(rd), str(e))); continue
        if got is None:
            skipped.append(rd.name); continue
        result, rows = got
        pd.DataFrame(rows).to_csv(rd / f"metrics_cov_per_batch{rsfx}.csv", index=False)
        out_json.write_text(json.dumps(result, indent=2))
        results.append(result)
        log.info(f"[{i}/{len(run_dirs)}] {rd.name}  "
                 f"gen_cov_offdiag={result['gen_cov_offdiag']:.5f} "
                 f"(floor {result['gen_cov_offdiag_floor']:.5f})  "
                 f"gt_cov_offdiag={result['gt_cov_offdiag']:.5f}  "
                 f"gen_rel={result['gen_cov_offdiag_rel']:.3f}  "
                 f"gt_rel={result['gt_cov_offdiag_rel']:.3f}")

    if results:
        out_csv = ROOT / args.out_dir / f"metrics_cov_scoreboard{sfx}{shard_tag}.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).to_csv(out_csv, index=False)
        log.info(f"wrote {rel(out_csv)}  ({len(results)} rows)")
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

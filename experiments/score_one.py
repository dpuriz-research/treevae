#!/usr/bin/env python
"""Score one trained zoo cell with equal-batch MMD2 and RDR Hellinger2.

This is the per-task scorer used by ``master_zoo.sbatch`` after training.  It
loads ``best_model.pt``, rebuilds the exact cohort bundle from the checkpoint
config, generates a batch-matched synthetic cohort, and writes:

  <run>/metrics.json
  <run>/metrics_per_batch.csv

Headline metrics use uniform batch weights: each selected batch contributes one
vote regardless of sample count.  Pooled metrics are also stored for context.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import build_model, load_bundle  # noqa: E402
from treevae.eval_metrics import (  # noqa: E402
    EQUAL_BATCH,
    MAX_HELLINGER2,
    adaptive_rdr_arch,
    clr,
    counts_to_props,
    per_batch_mmd2,
    rbf_mmd2,
    run_rdr,
    weighted_aggregate,
    aggregate_all_weightings,
    per_batch_diversity,
)
from treevae.logging_utils import log_context, setup_logging, stamp_df  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", help="trained run directory containing best_model.pt")
    src.add_argument("--config", help="config JSON; cfg['out_dir'] locates the run")
    p.add_argument("--device", default="cpu")
    p.add_argument("--cap-per-batch", type=int, default=200,
                   help="max real/generated samples per selected batch")
    p.add_argument("--min-batch-n", type=int, default=20,
                   help="ignore batches with fewer than this many real samples")
    p.add_argument("--max-batches", type=int, default=0,
                   help="0 = all eligible batches; otherwise largest N batches")
    p.add_argument("--mmd-cap", type=int, default=200,
                   help="within-batch cap for each MMD2 kernel calculation")
    p.add_argument("--mmd-pooled-cap", type=int, default=3000,
                   help="total-sample cap for the pooled MMD2 (O(N^2) kernel); keep it "
                        "well under sqrt(mem) — 3000 -> ~72 MB, safe on many-batch cohorts")
    p.add_argument("--gen-mode", choices=("prior", "vamp"), default="prior",
                   help="how to generate the synthetic cohort. 'prior' draws from "
                        "the model's own prior and is the honest generative test; "
                        "'vamp' encodes real reference samples and re-decodes them "
                        "at the target batch, which is anchored to real data and is "
                        "NOT a test of generative validity. Was hard-coded to 'vamp' "
                        "against the FULL cohort (see --vamp-holdout-frac).")
    p.add_argument("--vamp-holdout-frac", type=float, default=0.5,
                   help="gen-mode=vamp only: fraction of each batch reserved as the "
                        "VAMP reference pool and EXCLUDED from the scored real set, "
                        "so generated samples are never encodings of the very rows "
                        "they are compared against. 0 restores the old leaky behaviour.")
    p.add_argument("--allow-mode-fallback", action="store_true",
                   help="permit a model that cannot honour --gen-mode to fall back to "
                        "prior sampling. OFF by default: silently mixing VAMP and "
                        "prior generation across rows of one table compares two "
                        "different tasks.")
    p.add_argument("--rdr-folds", type=int, default=3)
    p.add_argument("--rdr-epochs", type=int, default=300,
                   help="upper bound for RDR ratio-net epochs; early stopping applies")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-rdr", action="store_true",
                   help="write MMD2 metrics only; useful for very quick smoke tests")
    return p.parse_args()


def _run_dir_from_args(args) -> Path:
    if args.run_dir:
        rd = Path(args.run_dir)
        return rd if rd.is_absolute() else ROOT / rd
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = json.loads(cfg_path.read_text())
    return ROOT / cfg["out_dir"]


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _select_batches(bundle: dict, min_batch_n: int, max_batches: int) -> list[int]:
    b_all = bundle["b_n"].numpy()
    uniq, cnt = np.unique(b_all, return_counts=True)
    keep = [(int(b), int(n)) for b, n in zip(uniq, cnt) if int(n) >= min_batch_n]
    keep.sort(key=lambda x: x[1], reverse=True)
    if max_batches and max_batches > 0:
        keep = keep[:max_batches]
    return [b for b, _ in keep]


def _batch_labels(bundle: dict) -> dict[int, str]:
    md = bundle["metadata"]
    if "batch_idx" in md.columns and "batch_label" in md.columns:
        return {int(k): str(v) for k, v in md.groupby("batch_idx")["batch_label"].first().items()}
    return {}


def _resolve_gen_mode(model, requested: str, allow_fallback: bool, log) -> str:
    """Decide the generation mode, refusing to substitute one for another silently.

    Models without an encoder (MB-GAN, the Polya-Gamma and conjugate-Gibbs
    samplers, DTMM) accept ``mode="vamp"`` for interface parity and then draw
    from the prior anyway. Scoring some rows of a comparison table under VAMP and
    others under prior sampling compares two different tasks, which is exactly
    what this guard exists to prevent -- so it is an ERROR unless explicitly
    waived, and the realised mode is recorded in metrics.json either way.
    """
    if requested != "vamp" or getattr(model, "supports_vamp", False):
        return requested
    msg = (f"{type(model).__name__} has no encoder and cannot honour "
           f"--gen-mode=vamp; it would silently sample from the prior.")
    if not allow_fallback:
        raise RuntimeError(msg + " Re-run with --gen-mode=prior (recommended, and "
                                 "comparable across every model), or pass "
                                 "--allow-mode-fallback to accept the substitution.")
    log.warning(msg + " Falling back to prior (--allow-mode-fallback).")
    return "prior"


def _split_vamp_pool(idx: np.ndarray, holdout_frac: float,
                     rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Split one batch's row indices into (scored, vamp_reference).

    Under the previous protocol the VAMP pool was the ENTIRE cohort, so the
    generated samples for a batch were encodings of -- among others -- the very
    rows they were then compared against, and h^2 partly measured reconstruction.
    """
    if holdout_frac <= 0 or len(idx) < 4:
        return idx, idx
    perm = rng.permutation(len(idx))
    n_ref = max(1, int(round(len(idx) * holdout_frac)))
    n_ref = min(n_ref, len(idx) - 1)              # always leave something to score
    return idx[perm[n_ref:]], idx[perm[:n_ref]]


def _generate_matched(model, bundle: dict, batches: list[int], cap: int,
                      rng: np.random.Generator, log, gen_mode: str = "prior",
                      vamp_holdout_frac: float = 0.5
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    counts_all = bundle["dataset"].counts
    b_all = bundle["b_n"]
    b_np = b_all.numpy()
    label_map = _batch_labels(bundle)

    # For VAMP, build the reference pool ONCE from the held-out halves of every
    # batch, so no scored row can be re-encoded into its own comparison set.
    ref_idx_all: list[np.ndarray] = []
    scored_idx: dict[int, np.ndarray] = {}
    for bid in batches:
        idx = np.where(b_np == bid)[0]
        keep, ref = _split_vamp_pool(idx, vamp_holdout_frac if gen_mode == "vamp" else 0.0, rng)
        scored_idx[bid] = keep
        ref_idx_all.append(ref)
    vamp_counts = vamp_s = None
    if gen_mode == "vamp":
        pool = np.concatenate(ref_idx_all)
        vamp_counts, vamp_s = counts_all[pool], b_all[pool]
        log.info(f"VAMP reference pool: {len(pool)} held-out rows "
                 f"({vamp_holdout_frac:.0%} of each batch), disjoint from the scored set")

    real_blocks, gen_blocks = [], []
    real_batch_keys, gen_batch_keys = [], []
    per_batch_rows = []
    with torch.no_grad():
        for pos, bid in enumerate(batches, start=1):
            idx = scored_idx[bid]
            n_real_total = len(idx)
            if n_real_total > cap:
                idx = rng.choice(idx, cap, replace=False)
            n = len(idx)
            if n == 0:
                continue
            real_blocks.append(counts_all[idx].numpy())
            out = model.generate(
                int(bid), n, mode=gen_mode,
                vamp_counts=vamp_counts, vamp_s=vamp_s,
                return_counts=True, apply_gate=True)
            gc = out[-1] if isinstance(out, tuple) else out
            gen_blocks.append(gc.detach().cpu().numpy() if torch.is_tensor(gc) else np.asarray(gc))
            key = str(int(bid))
            real_batch_keys += [key] * n
            gen_batch_keys += [key] * n
            per_batch_rows.append(dict(
                batch=key, batch_id=int(bid), batch_label=label_map.get(int(bid), str(bid)),
                n_real_total=int(n_real_total), n_scored=int(n)))
            if pos % 10 == 0 or pos == len(batches):
                log.info(f"generated matched batch {pos}/{len(batches)} "
                         f"(batch_id={bid}, n={n}, mode={gen_mode})")

    if not real_blocks:
        raise RuntimeError("no batches selected for scoring")
    return (
        np.concatenate(real_blocks),
        np.concatenate(gen_blocks),
        np.asarray(real_batch_keys),
        np.asarray(gen_batch_keys),
        {r["batch"]: r for r in per_batch_rows},
    )


def _parse_master_axes(run_dir: Path, cfg: dict) -> dict:
    rel = str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir)
    parts = Path(rel).parts
    variant = parts[-2] if len(parts) >= 2 else ""
    name = parts[-1]
    source = cfg.get("loader", "cmd")
    return dict(
        source=source,
        variant=variant,
        run_name=name,
        cohort=("hmc" if source == "hmc" else
                ("cmd_healthy" if "cmd_healthy" in variant else
                 "cmd_diseased" if "cmd_diseased" in variant else "")),
        dedup=("oneper" if cfg.get("one_per_subject") else "full"),
        model=cfg.get("model"),
        loss_mode=cfg.get("loss_mode", "elbo"),
        uz_type=cfg.get("uz_type", "xattn1"),
        kl_z_weight=float(cfg.get("kl_z_weight", 0.0)),
        beta=float(cfg.get("beta", 1.0)),
        beta_schedule=cfg.get("beta_schedule", "linear"),
        kl_warmup=int(cfg.get("kl_warmup", 20)),
        zero_inflated=bool(cfg.get("zero_inflated", True)),
        zi_gate_source=cfg.get("zi_gate_source", "batch"),
        latent_batch_re_mode=cfg.get("latent_batch_re_mode", "none"),
        latent_batch_re_conditioner=cfg.get(
            "latent_batch_re_conditioner", "mlp"),
        latent_dim=int(cfg.get("latent_dim", 0)),
        hidden=int(cfg.get("hidden", 0)),
        n_layers=int(cfg.get("n_layers", 0)),
        # "n_reads" (real per-sample depth) is not castable to int -- keep it
        # as the informational string it is; only the legacy fixed-depth case
        # is a number.
        count_depth=(cfg.get("count_depth", 0) if isinstance(cfg.get("count_depth"), str)
                     else int(cfg.get("count_depth", 0))),
        seed=int(cfg.get("seed", 0)),
        psi_cov=cfg.get("psi_cov"),
        psi_hetero=bool(cfg.get("psi_hetero", False)),
    )


def main():
    args = parse_args()
    run_dir = _run_dir_from_args(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    log, logfile = setup_logging("score_one_" + run_dir.name)
    log_context(log, args=vars(args))
    ckpt_path = run_dir / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} does not exist")

    device = torch.device(args.device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    log.info(f"run_dir={run_dir} model_type={ckpt.get('model_type')} K={ckpt.get('K')}")

    bundle = load_bundle(cfg, ROOT)
    model = build_model(ckpt, bundle, device)
    batches = _select_batches(bundle, args.min_batch_n, args.max_batches)
    if not batches:
        raise RuntimeError(f"no batches have >= {args.min_batch_n} samples")
    log.info(f"selected {len(batches)} batches for equal-batch scoring "
             f"(cap_per_batch={args.cap_per_batch}, max_batches={args.max_batches or 'all'})")

    gen_mode = _resolve_gen_mode(model, args.gen_mode, args.allow_mode_fallback, log)
    log.info(f"generation mode: requested={args.gen_mode} realised={gen_mode}"
             + (f" holdout={args.vamp_holdout_frac}" if gen_mode == "vamp" else ""))

    rng = np.random.default_rng(args.seed)
    real_c, gen_c, real_b, gen_b, batch_meta = _generate_matched(
        model, bundle, batches, args.cap_per_batch, rng, log,
        gen_mode=gen_mode, vamp_holdout_frac=args.vamp_holdout_frac)
    real_X = clr(counts_to_props(real_c))
    gen_X = clr(counts_to_props(gen_c))

    mmd_pb = per_batch_mmd2(real_X, gen_X, real_b, gen_b,
                            cap=args.mmd_cap, seed=args.seed)
    mmd_equal = float(mmd_pb["mmd2"].mean())
    # pooled MMD2 builds an O(N^2) kernel matrix, so cap the pooled sample at a
    # FIXED size — NOT mmd_cap*n_batches, which on a many-batch cohort (HMC: 390
    # batches -> ~50k) is a ~20 GB distance matrix that OOM-kills the job.
    pooled_cap = min(len(real_X), len(gen_X), args.mmd_pooled_cap)
    ri = rng.choice(len(real_X), pooled_cap, replace=False) if len(real_X) > pooled_cap else np.arange(len(real_X))
    gi = rng.choice(len(gen_X), pooled_cap, replace=False) if len(gen_X) > pooled_cap else np.arange(len(gen_X))
    mmd_pooled = rbf_mmd2(real_X[ri], gen_X[gi])
    log.info(f"MMD2 equal_batch={mmd_equal:.6f} pooled={mmd_pooled:.6f}")

    rdr_pb = pd.DataFrame({"batch": mmd_pb["batch"]})
    rdr_metrics = dict(global_hellinger2=float("nan"), pooled_mean_r=float("nan"),
                       pooled_mean_abs_dev=float("nan"))
    rdr_equal = dict(final_hellinger2=float("nan"), final_mean_r=float("nan"),
                     final_mean_abs_dev=float("nan"), weighting=EQUAL_BATCH)
    if not args.skip_rdr:
        arch = adaptive_rdr_arch(real_X.shape[1], len(real_X) + len(gen_X))
        arch["epochs"] = int(args.rdr_epochs)
        log.info(f"RDR arch={arch} folds={args.rdr_folds}")
        try:
            rdr_res = run_rdr(real_X, gen_X, real_b, gen_b, arch,
                              seed=args.seed, n_folds=args.rdr_folds,
                              progress_cb=lambda k, n: log.info(f"RDR fold {k}/{n} done"))
            rdr_pb = rdr_res["per_batch"]
            rdr_equal = weighted_aggregate(rdr_pb, EQUAL_BATCH)
            rdr_metrics = {
                "global_hellinger2": float(rdr_res["global_hellinger2"]),
                "pooled_mean_r": float(rdr_res["pooled_mean_r"]),
                "pooled_mean_abs_dev": float(rdr_res["pooled_mean_abs_dev"]),
            }
            log.info(f"RDR H2 equal_batch={rdr_equal['final_hellinger2']:.6f} "
                     f"pooled={rdr_metrics['global_hellinger2']:.6f}")
        except Exception as e:  # noqa: BLE001
            log.exception(f"RDR scoring failed; writing MMD2 metrics only: {e}")

    merge_keys = ["batch"]
    if {"n_real", "n_gen"}.issubset(rdr_pb.columns):
        merge_keys = ["batch", "n_real", "n_gen"]
    per_batch = mmd_pb.merge(rdr_pb, on=merge_keys, how="left")

    # Per-batch ALPHA/BETA diversity: richness, Shannon, Simpson, CLR sd,
    # effective rank, and mean-CLR displacement, real vs generated.
    #
    # This was defined in eval_metrics.per_batch_diversity and consumed by the
    # plotting scripts, but score_one never actually CALLED it -- so every run
    # scored through this entrypoint wrote a metrics_per_batch.csv that stopped
    # at hellinger2, and the diversity figures silently had nothing to draw.
    # (Older runs scored by score_zoo do carry the columns, which is why the gap
    # only showed up when a figure mixed the two vintages.)
    #
    # It is worth the extra columns: h2/MMD2 say a generator is wrong but not
    # HOW. Richness/effective rank separate "wrong shape" from "right shape,
    # wrong location" (large displacement, correct rank) -- the two failure
    # modes the gate analysis has to tell apart.
    try:
        div_pb = per_batch_diversity(real_X, gen_X,
                                     counts_to_props(real_c), counts_to_props(gen_c),
                                     real_b, gen_b)
        div_pb["batch"] = div_pb["batch"].astype(str)
        per_batch["batch"] = per_batch["batch"].astype(str)
        per_batch = per_batch.merge(div_pb, on="batch", how="left")
        log.info("per-batch diversity: %d batches, gen/real richness %.1f/%.1f",
                 len(div_pb), div_pb["gen_richness"].mean(), div_pb["real_richness"].mean())
    except Exception as e:  # noqa: BLE001
        log.exception(f"per-batch diversity failed; continuing without it: {e}")
    for col in ("batch_id", "batch_label", "n_real_total", "n_scored"):
        per_batch[col] = per_batch["batch"].map(
            lambda b: batch_meta.get(str(b), {}).get(col))
    first_cols = ["batch", "batch_id", "batch_label", "n_real_total", "n_scored"]
    per_batch = per_batch[first_cols + [c for c in per_batch.columns if c not in first_cols]]
    per_batch_stamped = stamp_df(per_batch)
    per_batch_stamped.to_csv(run_dir / "metrics_per_batch.csv", index=False)

    # Aggregate every per-batch column under every batch-weighting scheme
    # (equal / per_sample / sqrt_n / log_n) for BOTH headline metrics. The
    # historical *_equal_batch keys below are kept byte-identical so nothing
    # downstream breaks; these are additive, and `*_w_equal` reproduces them.
    weighting_metrics = aggregate_all_weightings(per_batch_stamped)
    if weighting_metrics:
        log.info("batch-weighting spread (%d batches):", weighting_metrics.get("batch_weight_n", 0))
        for col in ("hellinger2", "mmd2"):
            vals = {k.split("_w_")[-1]: v for k, v in weighting_metrics.items()
                    if k.startswith(f"{col}_w_")}
            if vals:
                log.info("  %-11s %s", col,
                         "  ".join(f"{k}={v:.6f}" for k, v in sorted(vals.items())))

    metrics = {
        **weighting_metrics,
        **_parse_master_axes(run_dir, cfg),
        "run_dir": str(run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir),
        "model_type": ckpt.get("model_type"),
        "K": int(bundle["K"]),
        "n_batches_total": int(bundle["n_batches"]),
        "n_batches_scored": int(len(batches)),
        "n_real_scored": int(len(real_c)),
        "n_gen_scored": int(len(gen_c)),
        "batch_weighting": "equal_per_batch",
        # RECORD the protocol, so a re-scored run is never confused with one
        # scored under the old leaky full-cohort VAMP default.
        "gen_mode_requested": args.gen_mode,
        "gen_mode": gen_mode,
        "vamp_holdout_frac": (args.vamp_holdout_frac if gen_mode == "vamp" else None),
        "mmd_gamma": mmd_pb.attrs.get("gamma"),
        "mmd2_equal_batch": mmd_equal,
        "mmd2_pooled": mmd_pooled,
        "rdr_hellinger2_equal_batch": rdr_equal["final_hellinger2"],
        "rdr_hellinger2_pooled": rdr_metrics["global_hellinger2"],
        "rdr_mean_r_equal_batch": rdr_equal["final_mean_r"],
        "rdr_mean_abs_dev_equal_batch": rdr_equal["final_mean_abs_dev"],
        "rdr_mean_r_pooled": rdr_metrics["pooled_mean_r"],
        "rdr_mean_abs_dev_pooled": rdr_metrics["pooled_mean_abs_dev"],
        "rdr_max_hellinger2": MAX_HELLINGER2,
        "score_params": {
            "cap_per_batch": args.cap_per_batch,
            "min_batch_n": args.min_batch_n,
            "max_batches": args.max_batches,
            "mmd_cap": args.mmd_cap,
            "rdr_folds": args.rdr_folds,
            "rdr_epochs": args.rdr_epochs,
            "seed": args.seed,
            "skip_rdr": args.skip_rdr,
            "gen_mode": gen_mode,
            "vamp_holdout_frac": args.vamp_holdout_frac,
        },
        "logfile": str(logfile),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=_jsonable) + "\n")
    log.info(f"wrote {run_dir / 'metrics.json'} and metrics_per_batch.csv")


if __name__ == "__main__":
    main()

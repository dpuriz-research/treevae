"""VAMP-mode scoring as an ADDITIONAL comparison point alongside the existing
prior-mode metrics.json, for exactly the runs the current deck plots read
from (docs/plot_eval_measures.py's zoo_cell() and docs/plot_loss_mode.py's
gold_core()). Does NOT touch metrics.json / metrics_per_batch.csv -- those
stay prior-only, the established protocol. Writes metrics_vamp.json /
metrics_per_batch_vamp.csv alongside them.

VAMP here: encode a held-out reference sample, decode at the target batch
(mode="vamp", vamp_holdout_frac=0.5 -- the leak fix from earlier this
project: the reference pool is a held-out half, not the whole scored cohort).
Gibbs models are skipped (supports_vamp=False, no encoder).

    python docs/score_vamp_comparison.py            # score everything in scope
    python docs/score_vamp_comparison.py --dry-run   # just print the plan
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from score_one import (
    _generate_matched, _parse_master_axes, _resolve_gen_mode, _select_batches, _jsonable,
)
from score_zoo import _bundle_signature
from treevae import build_model, load_bundle
from treevae.eval_metrics import (
    EQUAL_BATCH, MAX_HELLINGER2, adaptive_rdr_arch, clr, counts_to_props,
    per_batch_mmd2, rbf_mmd2, run_rdr, weighted_aggregate, per_batch_diversity,
)
from treevae.logging_utils import setup_logging, stamp_df

STYLES = ["vae", "paper"]                    # Gibbs has no encoder -- supports_vamp=False
FAMS = ["dm", "dtm", "ln", "ltn"]
GATES = ["nogate", "batchwide"]
ZOO_COHORTS = ["disease_nonnewborn", "hmc_qc"]

GOLD_TAG = {"dm": "dm_flat", "dtm": "dm_tree", "ln": "flat", "ltn": "tree"}
GOLD_COHORTS = ["combined4", "hmc_qc"]
LOSS_MODES = ["elbo", "elbo_mrvi"]


def build_plan(root: Path) -> list[Path]:
    plan = []
    for cohort in ZOO_COHORTS:
        for style in STYLES:
            for fam in FAMS:
                for gate in GATES:
                    rd = root / "outputs/gold" / cohort / f"{cohort}_zoo_{style}_{fam}_{gate}"
                    if (rd / "best_model.pt").exists():
                        plan.append(rd)
    for cohort in GOLD_COHORTS:
        for fam, tag in GOLD_TAG.items():
            for lm in LOSS_MODES:
                suffix = "_elbo_mrvi" if lm == "elbo_mrvi" else "_elbo"
                # combined4's gold-core cells carry an explicit "_iid_" sample_mode
                # tag (combined4_dm_elbo -> combined4_dm_iid_elbo); hmc_qc's don't.
                for name in (f"{cohort}_{fam}{suffix}", f"{cohort}_{fam}_iid{suffix}"):
                    rd = root / "outputs/gold" / cohort / name
                    if (rd / "best_model.pt").exists():
                        plan.append(rd)
                        break
    # de-dupe (zoo and gold-core naming can't collide, but be safe)
    seen, out = set(), []
    for p in plan:
        if p not in seen:
            seen.add(p); out.append(p)
    return out


def score_run_vamp(run_dir: Path, bundle: dict, args, log) -> dict | None:
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(ckpt, bundle, torch.device(args.device))
    if not getattr(model, "supports_vamp", False):
        log.info(f"SKIP {run_dir.name}: supports_vamp=False")
        return None
    batches = _select_batches(bundle, args.min_batch_n, args.max_batches)
    gen_mode = _resolve_gen_mode(model, "vamp", allow_fallback=False, log=log)

    rng = np.random.default_rng(args.seed)
    real_c, gen_c, real_b, gen_b, batch_meta = _generate_matched(
        model, bundle, batches, args.cap_per_batch, rng, log,
        gen_mode=gen_mode, vamp_holdout_frac=args.vamp_holdout_frac)
    real_X, gen_X = clr(counts_to_props(real_c)), clr(counts_to_props(gen_c))

    mmd_pb = per_batch_mmd2(real_X, gen_X, real_b, gen_b, cap=args.mmd_cap, seed=args.seed)
    mmd_equal = float(mmd_pb["mmd2"].mean())
    pooled_cap = min(len(real_X), len(gen_X), args.mmd_pooled_cap)
    ri = (rng.choice(len(real_X), pooled_cap, replace=False)
          if len(real_X) > pooled_cap else np.arange(len(real_X)))
    gi = (rng.choice(len(gen_X), pooled_cap, replace=False)
          if len(gen_X) > pooled_cap else np.arange(len(gen_X)))
    mmd_pooled = rbf_mmd2(real_X[ri], gen_X[gi])

    arch = adaptive_rdr_arch(real_X.shape[1], len(real_X) + len(gen_X))
    arch["epochs"] = int(args.rdr_epochs)
    rdr = run_rdr(real_X, gen_X, real_b, gen_b, arch, seed=args.seed, n_folds=args.rdr_folds)
    rdr_equal = weighted_aggregate(rdr["per_batch"], EQUAL_BATCH)

    real_props, gen_props = counts_to_props(real_c), counts_to_props(gen_c)
    div_pb = per_batch_diversity(real_X, gen_X, real_props, gen_props, real_b, gen_b)

    per_batch = mmd_pb.merge(rdr["per_batch"], on=["batch", "n_real", "n_gen"], how="left")
    per_batch = per_batch.merge(div_pb, on="batch", how="left")
    for col in ("batch_id", "batch_label", "n_real_total", "n_scored"):
        per_batch[col] = per_batch["batch"].map(lambda b: batch_meta.get(str(b), {}).get(col))
    stamp_df(per_batch).to_csv(run_dir / "metrics_per_batch_vamp.csv", index=False)

    div_summary = {}
    for col in ("real_richness", "gen_richness", "real_eff_rank", "gen_eff_rank",
                "mean_clr_displacement"):
        if col in per_batch:
            div_summary[f"{col}_mean"] = float(per_batch[col].mean(skipna=True))
    if "gen_richness" in per_batch and "real_richness" in per_batch:
        ratio = (per_batch["gen_richness"] / per_batch["real_richness"]).replace([np.inf, -np.inf], np.nan)
        div_summary["richness_ratio_mean"] = float(ratio.mean(skipna=True))
    if "gen_eff_rank" in per_batch and "real_eff_rank" in per_batch:
        ratio = (per_batch["gen_eff_rank"] / per_batch["real_eff_rank"]).replace([np.inf, -np.inf], np.nan)
        div_summary["eff_rank_ratio_mean"] = float(ratio.mean(skipna=True))

    metrics = {
        **_parse_master_axes(run_dir, cfg),
        **div_summary,
        "run_dir": str(run_dir.relative_to(ROOT)),
        "model_type": ckpt.get("model_type"),
        "K": int(bundle["K"]), "n_batches_total": int(bundle["n_batches"]),
        "n_batches_scored": len(batches),
        "n_real_scored": int(len(real_c)), "n_gen_scored": int(len(gen_c)),
        "batch_weighting": "equal_per_batch",
        "gen_mode_requested": "vamp", "gen_mode": gen_mode,
        "vamp_holdout_frac": args.vamp_holdout_frac,
        "mmd_gamma": mmd_pb.attrs.get("gamma"),
        "mmd2_equal_batch": mmd_equal, "mmd2_pooled": mmd_pooled,
        "rdr_hellinger2_equal_batch": rdr_equal["final_hellinger2"],
        "rdr_hellinger2_pooled": float(rdr["global_hellinger2"]),
        "rdr_mean_r_equal_batch": rdr_equal["final_mean_r"],
        "rdr_mean_abs_dev_equal_batch": rdr_equal["final_mean_abs_dev"],
        "rdr_mean_r_pooled": float(rdr["pooled_mean_r"]),
        "rdr_mean_abs_dev_pooled": float(rdr["pooled_mean_abs_dev"]),
        "rdr_max_hellinger2": MAX_HELLINGER2,
    }
    (run_dir / "metrics_vamp.json").write_text(json.dumps(metrics, indent=2, default=_jsonable) + "\n")
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--vamp-holdout-frac", type=float, default=0.5)
    p.add_argument("--cap-per-batch", type=int, default=200)
    p.add_argument("--min-batch-n", type=int, default=20)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--mmd-cap", type=int, default=200)
    p.add_argument("--mmd-pooled-cap", type=int, default=3000)
    p.add_argument("--rdr-folds", type=int, default=3)
    p.add_argument("--rdr-epochs", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only-cohorts", default="",
                   help="comma-separated cohort names to restrict the plan to "
                        "(e.g. 'combined4' to skip hmc_qc while hmc_data/ is unavailable)")
    args = p.parse_args()

    plan = build_plan(ROOT)
    if args.only_cohorts:
        keep = set(c.strip() for c in args.only_cohorts.split(","))
        plan = [rd for rd in plan if rd.parent.name in keep]
    if not args.overwrite:
        plan = [rd for rd in plan if not (rd / "metrics_vamp.json").exists()]
    print(f"plan: {len(plan)} runs")
    for rd in plan:
        print(" ", rd.relative_to(ROOT))
    if args.dry_run:
        return

    log, _ = setup_logging("score_vamp_comparison")
    bundle_cache: dict[tuple, dict] = {}
    results, skipped, failures = [], [], []
    for i, rd in enumerate(plan, 1):
        cfg = torch.load(rd / "best_model.pt", map_location="cpu", weights_only=False)["config"]
        sig = _bundle_signature(cfg)
        if sig not in bundle_cache:
            log.info(f"--- loading bundle (signature {sig[:3]}...) for {rd.name} ---")
            bundle_cache[sig] = load_bundle(cfg, ROOT)
        bundle = bundle_cache[sig]
        t0 = time.time()
        try:
            m = score_run_vamp(rd, bundle, args, log)
            if m is None:
                skipped.append(rd.name)
            else:
                results.append(m)
                log.info(f"[{i}/{len(plan)}] {rd.name}  vamp h2={m['rdr_hellinger2_equal_batch']:.5f} "
                         f"({time.time()-t0:.0f}s)")
        except Exception as e:  # noqa: BLE001
            log.info(f"[{i}/{len(plan)}] FAILED {rd.name}: {e!r}")
            failures.append((rd.name, repr(e)))
    log.info(f"done. scored={len(results)} skipped={len(skipped)} failed={len(failures)}")
    if failures:
        for name, err in failures:
            log.info(f"  FAILED {name}: {err}")


if __name__ == "__main__":
    main()

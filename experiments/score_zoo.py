#!/usr/bin/env python
"""score_zoo.py — score the inference x likelihood x gate factorial in bulk.

Wraps ``score_one``'s estimators but loads each cohort's bundle ONCE and reuses
it for every run in that cohort. Per-run bundle construction costs ~30 s on cMD
(the 10,430-tip tree prune) and minutes on HMC, so scoring 150+ cells one
subprocess at a time is dominated by redundant data loading.

Scope: every active-family run under <runs-root>/<cohort>/ with a best_model.pt
(--runs-root, default outputs/sec331 -- outputs/gold is not a default anywhere),
not just the "_zoo_" factorial cells -- gold-core, _best_, sweeps, MB-GAN, and
ad hoc one-off configs. Historical checkpoints from archived families are skipped.

Redundant cells are skipped by default and recorded rather than silently
dropped (``--include-redundant`` overrides):

  REDUNDANT  the batch_wide gate table is "was taxon k ever detected in batch b".
             On few-batch cohorts it SATURATES: combined4's table is all ones, so
             masking is the identity and the batchwide arm is bit-identical to
             its gate-free twin. Verified on the checkpoints themselves.

    python experiments/score_zoo.py --cohorts combined4,vatanen
    python experiments/score_zoo.py --all --gen-mode prior
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from score_one import (  # noqa: E402
    _batch_labels, _generate_matched, _parse_master_axes, _resolve_gen_mode,
    _select_batches, _jsonable,
)
from treevae import build_model, load_bundle  # noqa: E402
from treevae.eval_metrics import (  # noqa: E402
    EQUAL_BATCH, MAX_HELLINGER2, adaptive_rdr_arch, clr, counts_to_props,
    per_batch_diversity, per_batch_mmd2, rbf_mmd2, run_rdr, weighted_aggregate,
)
from treevae.logging_utils import log_context, setup_logging, stamp_df  # noqa: E402

#: cohorts ordered cheapest-first, so a long run produces usable output early.
COHORT_ORDER = ["vatanen", "hmp_ibdmdb", "jiez", "yachida", "combined4",
                "healthy_nonnewborn", "disease_nonnewborn", "hmc_qc"]
#: cohorts whose batch_wide table saturates -> the batchwide arm is a duplicate.
SATURATED = {"combined4", "vatanen", "hmp_ibdmdb", "jiez", "yachida"}
#: cohorts commonly carrying a matched-N subsample cap.
CAPPED = {"disease_nonnewborn", "healthy_nonnewborn", "hmc_qc"}
#: Model types this scorer will score. A checkpoint whose model_type is NOT
#: here is skipped -- which is correct for genuinely archived families, and was
#: a SILENT DATA GAP for pln/pln_tree: they were added to the catalogue after
#: this constant was written, so every PLN run was dropped with a log line
#: reading "skip archived model", and h2 came back 180/290 on outputs/sec331 and
#: 0/95 on outputs/sec331_pln while both jobs reported COMPLETED (2026-09-10).
#: Added here 2026-09-10. Both classes build, generate and reload through the
#: same build_model path every other family uses (tests/test_pln.py,
#: tests/test_poisson_root.py), so nothing else in the scorer needs to change.
ACTIVE_MODEL_TYPES = {"tree", "flat", "dm_tree", "dm_flat",
                      "ltn_cov", "ln_cov", "mbgan",
                      "pln", "pln_tree"}


#: config keys load_bundle actually reads (see loader.load_bundle / data.build_dataset
#: / hmc.build_hmc_dataset signatures) -- anything NOT in this list cannot change
#: which samples/taxa end up in the bundle, so it is safe to ignore for caching.
_BUNDLE_DATA_KEYS = (
    "loader", "min_prevalence", "one_per_subject", "dedup_seed",
    "dedup_before_cohort_filter", "row_filter_col", "row_filter_vals",
    "row_filter_diseases", "batch_presence_filters", "batch_presence_combine",
    "batch_presence_min_n", "batch_presence_min_n_scope", "batch_presence_order",
    "include_studies", "exclude_studies", "min_study_participants", "batch_col",
    "label_col", "tree_mode", "sample_type", "sample_type_exclude", "min_depth",
    "min_richness", "min_study_samples", "tree_path", "data_dir", "max_samples",
    "regions", "subject_col", "top_n", "rand_n",
    "count_depth", "seed",
    "exact_taxa_filter", "exclude_fully_unclassified_taxa",
    "require_all_tree_taxa",
)


def _bundle_signature(cfg: dict) -> tuple:
    """Hashable key for the ACTUAL data a config would load, so bundle caching
    can't conflate e.g. a cohort's full and one_per_subject variants just
    because they share a directory name."""
    return tuple((k, json.dumps(cfg.get(k), sort_keys=True, default=str))
                 for k in _BUNDLE_DATA_KEYS)


def _same_weights(a: Path, b: Path) -> bool:
    """True iff two checkpoints hold bit-identical tensors."""
    if not (a.exists() and b.exists()):
        return False
    A = torch.load(a, map_location="cpu", weights_only=False)["state_dict"]
    B = torch.load(b, map_location="cpu", weights_only=False)["state_dict"]
    return all(torch.equal(A[k], B[k]) for k in A
               if torch.is_tensor(A[k]) and torch.is_tensor(B.get(k)))


def classify(run_dir: Path, cohort: str, row: str, lik: str, gate: str) -> tuple[str, str]:
    """What to do with one run.

    The old free_bits / matched-N "retrain" rules are GONE: those defects were
    fixed and the affected cells retrained on 2026-08-11, so refusing to score
    them would now be the bug.

    Redundancy is VERIFIED rather than assumed. The batch_wide table saturates on
    few-batch cohorts, which USUALLY makes the batchwide arm identical to its
    gate-free twin -- but only when both were trained from the same code. After a
    partial retrain the two arms can be different vintages, and 14 of 60 pairs
    are no longer identical. Comparing the weights costs one load and cannot go
    stale the way a hard-coded cohort list does."""
    # CAVEAT for the gibbs row: fit() never touches gate state (batch_wide is
    # applied only inside generate()/reconstruct()), so batchwide/nogate weights
    # are trivially identical for EVERY cohort, saturated or not -- the weight
    # check is not actually informative there. It is safe only because it is
    # gated behind `cohort in SATURATED`, an independently-verified data fact
    # (the batch_wide table itself is all-ones on these 5 cohorts), so this
    # branch is never reached for a gibbs cell on a non-saturated cohort. Do not
    # widen SATURATED without re-verifying table content, and do not lean on this
    # check to prove gibbs-row redundancy on cohorts outside that set.
    if gate == "batchwide" and cohort in SATURATED:
        twin = run_dir.parent / run_dir.name.replace("_batchwide", "_nogate")
        if _same_weights(run_dir / "best_model.pt", twin / "best_model.pt"):
            return "redundant", "weights bit-identical to its nogate twin"
    return "score", ""


def is_stale(run_dir: Path, metrics_name: str = "metrics.json") -> bool:
    """metrics(_<mode>).json missing, or older than the checkpoint it describes.

    Needed because a retrained cell keeps the PREVIOUS checkpoint's metrics.json
    sitting beside it, and an existence check alone would silently report the old
    model's numbers for the new model. ``metrics_name`` must match the file the
    requested gen_mode actually writes (see ``score_run``'s suffix) -- checking
    the prior-mode file while scoring vamp would see it as perpetually fresh and
    skip every run without ever producing a metrics_vamp.json."""
    m, c = run_dir / metrics_name, run_dir / "best_model.pt"
    return not m.exists() or m.stat().st_mtime < c.stat().st_mtime


def score_run(run_dir: Path, bundle: dict, args, log) -> dict:
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(ckpt, bundle, torch.device(args.device))
    batches = _select_batches(bundle, args.min_batch_n, args.max_batches)
    gen_mode = _resolve_gen_mode(model, args.gen_mode, args.allow_mode_fallback, log)

    rng = np.random.default_rng(args.seed)
    real_c, gen_c, real_b, gen_b, batch_meta = _generate_matched(
        model, bundle, batches, args.cap_per_batch, rng, log,
        gen_mode=gen_mode, vamp_holdout_frac=args.vamp_holdout_frac)
    real_X, gen_X = clr(counts_to_props(real_c)), clr(counts_to_props(gen_c))

    mmd_pb = per_batch_mmd2(real_X, gen_X, real_b, gen_b, cap=args.mmd_cap,
                            seed=args.seed)
    mmd_equal = float(mmd_pb["mmd2"].mean())
    pooled_cap = min(len(real_X), len(gen_X), args.mmd_pooled_cap)
    ri = (rng.choice(len(real_X), pooled_cap, replace=False)
          if len(real_X) > pooled_cap else np.arange(len(real_X)))
    gi = (rng.choice(len(gen_X), pooled_cap, replace=False)
          if len(gen_X) > pooled_cap else np.arange(len(gen_X)))
    mmd_pooled = rbf_mmd2(real_X[ri], gen_X[gi])

    arch = adaptive_rdr_arch(real_X.shape[1], len(real_X) + len(gen_X))
    arch["epochs"] = int(args.rdr_epochs)
    rdr = run_rdr(real_X, gen_X, real_b, gen_b, arch, seed=args.seed,
                  n_folds=args.rdr_folds)
    rdr_equal = weighted_aggregate(rdr["per_batch"], EQUAL_BATCH)

    real_props, gen_props = counts_to_props(real_c), counts_to_props(gen_c)
    div_pb = per_batch_diversity(real_X, gen_X, real_props, gen_props, real_b, gen_b)

    # gen_mode-aware filenames: prior stays on the established metrics.json /
    # metrics_per_batch.csv names (untouched, so every existing reader keeps
    # working); any other mode (vamp) gets its own metrics_<mode>.json /
    # metrics_per_batch_<mode>.csv beside it, matching the convention
    # docs/score_vamp_comparison.py already established -- so scoring the same
    # run under both modes never clobbers the other's result.
    suffix = "" if args.gen_mode == "prior" else f"_{args.gen_mode}"

    per_batch = mmd_pb.merge(rdr["per_batch"], on=["batch", "n_real", "n_gen"], how="left")
    per_batch = per_batch.merge(div_pb, on="batch", how="left")
    for col in ("batch_id", "batch_label", "n_real_total", "n_scored"):
        per_batch[col] = per_batch["batch"].map(
            lambda b: batch_meta.get(str(b), {}).get(col))
    stamp_df(per_batch).to_csv(run_dir / f"metrics_per_batch{suffix}.csv", index=False)

    # cohort-level summary of the per-batch diversity columns, so the "which
    # batches are hard and why" question (rank-off vs. displaced vs. both, and
    # now richness/Shannon as headline alpha-diversity fidelity) is answerable
    # from metrics.json alone without re-opening every CSV.
    div_summary = {}
    for col in ("real_richness", "gen_richness", "real_shannon", "gen_shannon",
                "real_eff_rank", "gen_eff_rank", "mean_clr_displacement"):
        if col in per_batch:
            div_summary[f"{col}_mean"] = float(per_batch[col].mean(skipna=True))
    if "gen_richness" in per_batch and "real_richness" in per_batch:
        ratio = (per_batch["gen_richness"] / per_batch["real_richness"]).replace(
            [np.inf, -np.inf], np.nan)
        div_summary["richness_ratio_mean"] = float(ratio.mean(skipna=True))
    if "gen_shannon" in per_batch and "real_shannon" in per_batch:
        ratio = (per_batch["gen_shannon"] / per_batch["real_shannon"]).replace(
            [np.inf, -np.inf], np.nan)
        div_summary["shannon_ratio_mean"] = float(ratio.mean(skipna=True))
    if "gen_eff_rank" in per_batch and "real_eff_rank" in per_batch:
        ratio = (per_batch["gen_eff_rank"] / per_batch["real_eff_rank"]).replace(
            [np.inf, -np.inf], np.nan)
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
        "gen_mode_requested": args.gen_mode, "gen_mode": gen_mode,
        "vamp_holdout_frac": (args.vamp_holdout_frac if gen_mode == "vamp" else None),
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
    (run_dir / f"metrics{suffix}.json").write_text(
        json.dumps(metrics, indent=2, default=_jsonable) + "\n")
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", default="outputs/sec331",
                   help="tree of trained runs to score, as <root>/<cohort>/<run>. "
                        "Defaults to outputs/sec331; the other sweeps are "
                        "outputs/sec331_pln and outputs/sec331_rootdepth. "
                        "outputs/gold is NOT a default anywhere -- pass it "
                        "explicitly if you ever want it.")
    p.add_argument("--cohorts", default="", help="comma-separated; default = --all order")
    p.add_argument("--all", action="store_true")
    p.add_argument("--name-filter", default="",
                   help="only score runs whose directory name contains this "
                        "substring (e.g. '_sigz_'). Combine with --overwrite to "
                        "force a re-score scoped to one sweep -- --overwrite alone "
                        "touches EVERY run dir found in the cohort, including "
                        "unrelated older sweeps sharing the same cohort folder.")
    p.add_argument("--name-regex", default="",
                   help="only score run-directory names matching this regular "
                        "expression; useful for signature-aware array shards")
    p.add_argument("--device", default="cpu")
    p.add_argument("--gen-mode", choices=("prior", "vamp"), default="prior")
    p.add_argument("--vamp-holdout-frac", type=float, default=0.5)
    p.add_argument("--allow-mode-fallback", action="store_true")
    p.add_argument("--cap-per-batch", type=int, default=200)
    p.add_argument("--min-batch-n", type=int, default=20)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--mmd-cap", type=int, default=200)
    p.add_argument("--mmd-pooled-cap", type=int, default=3000)
    p.add_argument("--rdr-folds", type=int, default=3)
    p.add_argument("--rdr-epochs", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--include-redundant", action="store_true")
    p.add_argument("--overwrite", action="store_true",
                   help="re-score runs that already have metrics.json")
    p.add_argument("--shard", default="",
                   help="'i/n' — score only every n-th run starting at i. For "
                        "SLURM arrays over a cohort with more runs than fit one "
                        "walltime (hmc_qc has 100+). Striped, not blocked, so "
                        "every shard gets a mix of cheap and expensive cells.")
    p.add_argument("--scoreboard-tag", default="",
                   help="unique suffix for the convenience roll-up CSV; per-run "
                        "metrics filenames are unaffected")
    args = p.parse_args()
    name_regex = re.compile(args.name_regex) if args.name_regex else None

    log, _ = setup_logging("score_zoo")
    log_context(log, args=vars(args))
    # --runs-root added 2026-09-08: this was hardcoded to outputs/gold, so the
    # h2/MMD2 pipeline could not reach the sec331 sweeps at all. The scoreboard
    # CSV follows the root, so two roots cannot overwrite each other's roll-up.
    runs_root = Path(args.runs_root)
    if not runs_root.is_absolute():
        runs_root = ROOT / runs_root
    if not runs_root.is_dir():
        raise SystemExit(f"--runs-root {runs_root} is not a directory")
    # Cohorts are DISCOVERED from runs_root, not taken from a hardcoded list:
    # the sec331 roots hold combined10 (which COHORT_ORDER never had) and none
    # of the single-study cohorts, so a fixed list would silently skip real work
    # and waste tasks looking for cohorts that are not there. COHORT_ORDER is
    # kept only to ORDER what is found (cheapest-first); anything unknown to it
    # sorts after, alphabetically.
    if args.cohorts:
        cohorts = [c.strip() for c in args.cohorts.split(",") if c.strip()]
    else:
        found = sorted(d.name for d in runs_root.iterdir()
                       if d.is_dir() and not d.name.startswith("_"))
        rank = {c: i for i, c in enumerate(COHORT_ORDER)}
        cohorts = sorted(found, key=lambda c: (rank.get(c, len(rank)), c))
        log.info(f"cohorts discovered under {runs_root}: {cohorts}")

    plan, skipped = [], []
    for coh in cohorts:
        coh_dir = runs_root / coh
        if not coh_dir.is_dir():
            continue
        # EVERY run directory for this cohort, not just the "_zoo_" factorial
        # cells -- gold-core, _best_, arch/goldstd/prevalence/ltnreg sweeps,
        # MB-GAN, one-per-subject, and ad hoc sweeps like
        # _latentsweep_ all live under the same outputs/gold/<cohort>/ and are
        # equally in scope for a comprehensive per-batch pass. Only "_zoo_"
        # names carry the redundant-gate-arm heuristic; everything else always
        # scores (classify() is a no-op for a name it doesn't recognise).
        metrics_name = ("metrics.json" if args.gen_mode == "prior"
                        else f"metrics_{args.gen_mode}.json")
        for rd in sorted(p.parent for p in coh_dir.glob("*/best_model.pt")):
            if args.name_filter and args.name_filter not in rd.name:
                continue
            if name_regex is not None and name_regex.search(rd.name) is None:
                continue
            if not (args.overwrite or is_stale(rd, metrics_name)):
                skipped.append((rd.name, "already scored, up to date")); continue
            verdict, why = ("score", "")
            if "_zoo_" in rd.name:
                # Historical factorial names end in exactly row_likelihood_gate.
                # New named zoos carry many explicit axes after ``_zoo_``; they
                # are not eligible for that old three-token redundancy rule.
                tokens = rd.name.split("_zoo_", 1)[1].split("_")
                if len(tokens) == 3:
                    row, lik, gate = tokens
                    verdict, why = classify(rd, coh, row, lik, gate)
            if verdict == "redundant" and not args.include_redundant:
                skipped.append((rd.name, why)); continue
            plan.append((coh, rd))

    shard_tag = ""
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        if not (0 <= si < sn):
            raise SystemExit(f"--shard {args.shard!r}: need 0 <= i < n")
        plan = plan[si::sn]
        shard_tag = f"_shard{si}of{sn}"
        log.info(f"shard {si}/{sn}: {len(plan)} of the matched runs")
    if args.scoreboard_tag:
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.scoreboard_tag)
        shard_tag = f"_{safe_tag}"

    log.info(f"scoring {len(plan)} runs; skipping {len(skipped)}")
    results, failures = [], []
    # Cache bundles by DATA SIGNATURE, not by cohort name. The "_zoo_" cells all
    # share a byte-identical data block by construction, so cohort-name reuse
    # was always safe there -- but broadening this script to every run under
    # outputs/gold/<cohort>/ pulls in _ops_ (one_per_subject) and
    # prevalence_sweep variants that carry the SAME cohort name with a
    # DIFFERENT N/K (verified: 2 distinct signatures already present under
    # combined4/ alone). Reusing the first one's bundle for the rest would
    # silently score those runs against the wrong samples/taxa.
    bundle_cache: dict[tuple, dict] = {}
    for i, (coh, rd) in enumerate(plan, 1):
        checkpoint = torch.load(rd / "best_model.pt", map_location="cpu",
                                weights_only=False)
        model_type = checkpoint.get("model_type", "tree")
        if model_type not in ACTIVE_MODEL_TYPES:
            log.warning(
                f"[{i}/{len(plan)}] {rd.name}: SKIPPED -- model_type "
                f"{model_type!r} is not in ACTIVE_MODEL_TYPES. If that family "
                "is current, this is a silent gap in the scoreboard, not an "
                "intentional exclusion; add it to the set.")
            continue
        cfg = checkpoint["config"]
        sig = _bundle_signature(cfg)
        if sig not in bundle_cache:
            log.info(f"--- loading bundle for {coh} (signature {sig[:3]}...) ---")
            bundle_cache[sig] = load_bundle(cfg, ROOT)
        bundle = bundle_cache[sig]
        t0 = time.time()
        try:
            m = score_run(rd, bundle, args, log)
            results.append(m)
            log.info(f"[{i}/{len(plan)}] {rd.name}  h2={m['rdr_hellinger2_equal_batch']:.6f} "
                     f"mmd2={m['mmd2_equal_batch']:.6f}  ({time.time()-t0:.0f}s)")
        except Exception as e:  # noqa: BLE001
            failures.append((rd.name, repr(e)))
            log.error(f"[{i}/{len(plan)}] {rd.name} FAILED: {e}")
            traceback.print_exc()

    # Per-shard CSV: every shard writes its OWN roll-up, otherwise concurrent
    # array tasks race on one file and the last writer wins. The per-run
    # metrics.json / metrics_per_batch.csv are written by score_run either way,
    # so those are complete regardless; only this convenience roll-up is split.
    out = runs_root / f"_zoo_scoreboard{shard_tag}.csv"
    if results:
        pd.DataFrame(results).to_csv(out, index=False)
        log.info(f"wrote {out}")
    log.info(f"done: {len(results)} scored, {len(failures)} failed, {len(skipped)} skipped")
    for n, e in failures:
        log.info(f"  FAILED {n}: {e}")


if __name__ == "__main__":
    main()

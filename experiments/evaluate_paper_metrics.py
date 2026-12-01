#!/usr/bin/env python
"""Score trained runs on exactly three measures (and no others): Ground Truth
Evaluation, Generative Fidelity, and Batch Predictability, as specified by an
external evaluation writeup. This is a SEPARATE, purpose-built scorer -- it
does not reuse this project's own h2/MMD2/RDR pipeline (score_one.py/
score_zoo.py), because the formulas below do not match those metrics exactly
(different aggregation, an unbiased two-sample distance rather than a trained
discriminator, richness error rather than the ratio/displacement statistics
eval_metrics.py already reports).

METRIC SET CHANGED 2026-09-08. Shannon and Aitchison were both REMOVED by
explicit decision. What remains is one distance (Bray-Curtis, as a two-sample
energy statistic) and one alpha-diversity summary (richness, reported as the
root of its squared error). Score JSONs written before this date carry
gt_aitchison/gen_aitchison/gt_shannon_sq/gen_shannon_sq keys that are no longer
produced, so a table must not mix vintages -- rescore every run it draws on.

1. GROUND TRUTH EVALUATION (posterior reconstruction)
   For each real sample y_{b,n}, draw M posterior reconstructions
   u_hat -> z_hat -> y_hat (model.reconstruct_predictive, cov_free=False, so
   z_hat carries the sample's own batch effect -- matching the "u -> z -> y"
   notation). Report mean Bray-Curtis distance from y to its own M
   reconstructions, averaged per-sample then equally across batches; plus
   squared error in richness, same per-sample-then-M-then-batch-equal-weighted
   averaging, and its root ``gt_richness_rmse`` in taxa.

2. GENERATIVE FIDELITY (prior samples)
   For each batch b, draw M prior samples u_tilde ~ p(u), z_tilde ~ p(z|u,b),
   x_tilde ~ F(N, z_tilde) (model.generate(batch_id=b, mode="prior")).
   D_b is the bias-corrected (U-statistic) two-sample distance:
     D_b = 2/(N_b*M) sum_{n,m} d(y_n, ytilde_m)
           - 1/(N_b(N_b-1)) sum_{n!=n'} d(y_n, y_n')
           - 1/(M(M-1)) sum_{m!=m'} d(ytilde_m, ytilde_m')
   computed with Bray-Curtis, then averaged equally across batches. Richness
   here compares the batch-level MEAN (not per-sample), squared once per batch,
   averaged equally across batches, and rooted as ``gen_richness_rmse`` -- a
   different formula from Ground Truth Evaluation's, by design (see the
   writeup): this section asks about the batch's aggregate profile, not
   per-sample fidelity. The two RMSEs share units but NOT meaning; do not
   compare them to each other.

3. BATCH PREDICTABILITY
   A held-out (cross-validated) classifier predicts batch from the posterior
   MEAN representation, reported as balanced accuracy -- separately for u
   (encode_u) and z (posterior _apply_uz). Acc_u < Acc_z is the "successful
   batch correction" signature the writeup names explicitly.

HELD-OUT RUNS (cfg["holdout"], treevae.holdout). A checkpoint trained with a
holdout split is scored on its TEST rows only, always -- there is no flag that
scores it in-sample. Every real row any measure reads (measure 1's
reconstruction targets, measure 2's reference sample, measure 3's probe rows)
is a test row, and a batch is scored when it has >= --min-batch-n TEST rows.
The model is rebuilt from the training bundle, so its generation depth pool is
the one it trained with. The split is re-derived and checked against the
checkpoint before anything is scored. Files gain a ``_test`` suffix
(metrics_paper_test[_T<t>_c<c>].json), and --require-holdout refuses any run
without a split. Checkpoints without one score on the full cohort, as before.

Excluded: mbgan (no encoder, no u/z posterior at all -- measures 1 and 3 do
not apply to it; scoring it on measure 2 alone under this same script would
silently mix an incomplete row into the same table, so it is skipped outright,
consistent with score_zoo.py's own ACTIVE_MODEL_TYPES boundary).

Usage:
    python experiments/evaluate_paper_metrics.py --cohorts combined4,disease_nonnewborn,healthy_nonnewborn
    python experiments/evaluate_paper_metrics.py --run-dir outputs/sec331/combined4/combined4_ltn_lowrank_uzmhattn
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import build_model, bundle_signature, load_bundle  # noqa: E402
from treevae.holdout import eval_mask, eval_view  # noqa: E402
from treevae.logging_utils import log_context, setup_logging  # noqa: E402

#: model types with a real u/z posterior. mbgan has neither -- see docstring.
ACTIVE_MODEL_TYPES = {"tree", "flat", "dm_tree", "dm_flat", "ltn_cov", "ln_cov",
                      "pln", "pln_tree"}

RNG_SEED = 0


# ── distances ────────────────────────────────────────────────────────────────

def bray_curtis(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise Bray-Curtis distance, A:(n,K) B:(m,K) -> (n,m)."""
    num = np.abs(A[:, None, :] - B[None, :, :]).sum(-1)
    den = (A[:, None, :] + B[None, :, :]).sum(-1)
    return num / np.clip(den, 1e-12, None)


#: Bray-Curtis is the ONLY distance this scorer reports (2026-09-08). Aitchison
#: was removed by explicit decision, not because it was wrong: it is Euclidean
#: distance on CLR, a proper metric of negative type, so its energy statistic
#: carries the non-negative/zero-iff-equal guarantee Bray-Curtis does not. Any
#: run scored before this date carries gt_aitchison/gen_aitchison keys that are
#: no longer produced; rescore rather than mixing the two vintages.
DISTANCES = {"bray_curtis": bray_curtis}


def richness(P: np.ndarray) -> np.ndarray:
    return (P > 0).sum(-1).astype(float)


def energy_distance(real: np.ndarray, gen: np.ndarray, dist_fn, cap: int, rng) -> float:
    """The bias-corrected two-sample distance D_b, exactly as specified:
    2*mean(cross) - mean(within-real, i!=j) - mean(within-gen, i!=j).
    real/gen subsampled to `cap` rows each for the within-batch terms' O(n^2)
    cost -- matches this project's own cap_per_batch convention elsewhere."""
    if len(real) > cap:
        real = real[rng.choice(len(real), cap, replace=False)]
    if len(gen) > cap:
        gen = gen[rng.choice(len(gen), cap, replace=False)]
    n, m = len(real), len(gen)
    cross = dist_fn(real, gen).mean()
    within_real = 0.0
    if n > 1:
        d = dist_fn(real, real)
        within_real = (d.sum() - np.trace(d)) / (n * (n - 1))
    within_gen = 0.0
    if m > 1:
        d = dist_fn(gen, gen)
        within_gen = (d.sum() - np.trace(d)) / (m * (m - 1))
    return float(2 * cross - within_real - within_gen)


#: Rows per batch PER SIDE fed to the RDR ratio model. Capping is needed because
#: the fit is the dominant cost on hmc_qc (two fits/run over ~218k pooled rows),
#: but it MUST be stratified by batch rather than global. H^2 here is aggregated
#: equal-per-batch, and weighted_aggregate() DROPS batches whose per-batch
#: Hellinger came back NaN -- so a global cap would leave the smallest studies
#: with a handful of rows, silently delete them from the average, and quietly
#: redefine "equal-batch" as "equal over whichever batches survived". A per-batch
#: cap keeps every batch present: large ones are thinned, small ones kept whole.
#:
#: The ratio MODEL is still fit on the pooled sample, so it sees every batch and
#: is not starved; only the per-batch Hellinger is computed on the capped slice,
#: and that is an average over ratio values, which converges quickly.
RDR_CAP_PER_BATCH = 150

#: Matches score_zoo/score_one's --rdr-epochs. adaptive_rdr_arch() returns 500;
#: leaving it there made this scorer's fit 1.67x score_zoo's for no gain and
#: broke comparability between the two h^2 columns.
RDR_EPOCHS = 300

#: Set by --no-h2. h^2 is the only part of this scorer that FITS a model (an RDR
#: ratio net, RDR_EPOCHS, twice per run -- once per draw type), but skipping it
#: is a MODEST saving, not a large one: measured on a combined4 LTN run,
#: 10.2s -> 9.2s end to end, ~10%. The RDR input is capped at
#: RDR_CAP_PER_BATCH per batch per side, so the fit grows with batch count and
#: the share is larger on hmc_qc (322 batches) -- but measure 3's
#: cross-validated classifier scales the same way and still dominates. Use this
#: flag because a table does not want the column, not to go faster.
#: The keys are still WRITTEN, as NaN, because a table must not have to cope
#: with two different JSON schemas -- see the 2026-09-08 metric-set change;
#: h2_fitted in the JSON separates "skipped" from "the fit returned NaN".
SKIP_H2 = False


def _hellinger2_equal_batch(real_X, gen_X, real_b, gen_b, seed: int) -> float:
    """Equal-per-batch RDR squared Hellinger, H^2(P, (P+Q)/2).

    Same estimator and same aggregation as score_zoo/score_one's headline
    ``rdr_hellinger2_equal_batch``, so a number produced here is directly
    comparable with those. 0 = matching distributions, 0.293 = disjoint support.

    Called TWICE per run, on the two draw types this script already makes:
    measure 1's posterior reconstructions and measure 2's prior draws. That is
    the whole point -- reconstruction and generation were previously reported on
    Bray-Curtis separately but shared a single, prior-only H^2, so the two
    regimes could not be compared on the metric the thesis leads with.
    """
    if SKIP_H2:
        return float("nan")
    from treevae.eval_metrics import (EQUAL_BATCH, adaptive_rdr_arch, clr,
                                      run_rdr, weighted_aggregate)
    # CLR, not raw proportions. score_zoo/score_one feed the ratio model
    # clr(props), and the choice is not cosmetic: on the simplex a taxon at
    # 1e-6 and one at 0 are almost the same point, while in CLR they are far
    # apart, which is exactly the difference H^2 is meant to see. Feeding raw
    # proportions gave 0.0345 on a checkpoint score_zoo scores at 0.2001.
    real_X = clr(np.asarray(real_X, dtype=float))
    gen_X = clr(np.asarray(gen_X, dtype=float))
    if len(real_X) < 6 or len(gen_X) < 6:
        return float("nan")       # run_rdr needs >= 2 * n_folds on each side
    arch = adaptive_rdr_arch(real_X.shape[1], len(real_X) + len(gen_X))
    arch["epochs"] = RDR_EPOCHS
    # BOTH callers are decorated @torch.no_grad() -- they only ever ran forward
    # passes before. run_rdr FITS a ratio model, so it needs autograd, and under
    # the inherited no-grad context it dies with "element 0 of tensors does not
    # require grad". Re-enable it for the fit only; the model draws above stay
    # under no_grad, since they are still pure inference.
    with torch.enable_grad():
        rdr = run_rdr(real_X, gen_X, np.asarray(real_b), np.asarray(gen_b),
                      arch, seed=seed)
    return float(weighted_aggregate(rdr["per_batch"], EQUAL_BATCH)["final_hellinger2"])


# ── measure 1: ground truth evaluation (posterior reconstruction) ──────────

@torch.no_grad()
def ground_truth_eval(model, bundle, batches, m_draws: int, cap_per_batch: int, rng,
                      rows=None) -> dict:
    """``rows``: boolean mask of the real rows to score (None = all of them)."""
    counts_all, s_all = bundle["dataset"].counts, bundle["dataset"].b_n
    keep = eval_mask(len(s_all), None) if rows is None else rows
    per_batch = {k: [] for k in ("bray_curtis", "richness_sq")}
    rX, gX, rb, gb = [], [], [], []      # pooled clouds for the H^2 estimator
    for b in batches:
        idx = np.flatnonzero((s_all.numpy() == b) & keep)
        if len(idx) > cap_per_batch:
            idx = rng.choice(idx, cap_per_batch, replace=False)
        counts_b, s_b = counts_all[idx], s_all[idx]
        real_props = (counts_b / counts_b.sum(-1, keepdim=True)).numpy()
        real_rich = richness(real_props)

        rep_counts = model.reconstruct_predictive(counts_b, s_b, n_rep=m_draws,
                                                   cov_free=False)  # (M, n, K)
        rep_props = (rep_counts / rep_counts.sum(-1, keepdim=True)).numpy()

        bc = np.stack([bray_curtis(real_props[i:i+1], rep_props[:, i]).ravel()
                       for i in range(len(idx))]).mean(-1)     # per-sample mean over M
        rich_sq = ((real_rich[None, :] - richness(rep_props)) ** 2).mean(0)  # mean over M

        per_batch["bray_curtis"].append(float(bc.mean()))
        per_batch["richness_sq"].append(float(rich_sq.mean()))
        # One reconstruction per real row (the first of the M draws), so the
        # two clouds are the same size and the mixture (P+Q)/2 the H^2 is
        # defined against stays balanced -- exactly as in the prior-mode scorer.
        # Thinned PER BATCH (never globally) -- see RDR_CAP_PER_BATCH.
        n_h2 = min(len(real_props), len(rep_props[0]), RDR_CAP_PER_BATCH)
        sub = (rng.choice(len(real_props), n_h2, replace=False)
               if len(real_props) > n_h2 else np.arange(n_h2))
        rX.append(real_props[sub]);   rb.append(np.full(n_h2, b))
        gX.append(rep_props[0][sub]); gb.append(np.full(n_h2, b))
    out = {f"gt_{k}": float(np.mean(v)) for k, v in per_batch.items()}
    out["gt_hellinger2_equal_batch"] = _hellinger2_equal_batch(
        np.concatenate(rX), np.concatenate(gX),
        np.concatenate(rb), np.concatenate(gb), RNG_SEED)
    # Reported statistic is the ROOT of the mean squared richness error, in
    # taxa. Note it is NOT comparable with gen_richness_rmse: this one squares a
    # PER-SAMPLE error (y vs its own M reconstructions) before averaging, while
    # measure 2 squares a difference of BATCH MEANS. Same units, different
    # question -- see the 2026-09-08 investigation note on this exact point.
    out["gt_richness_rmse"] = float(np.sqrt(out["gt_richness_sq"]))
    return out


# ── measure 2: generative fidelity (prior samples) ──────────────────────────

@torch.no_grad()
def generative_fidelity(model, bundle, batches, m_draws: int, cap_per_batch: int,
                        rng, gen_floor: int = 200, rows=None) -> dict:
    counts_all, s_all = bundle["dataset"].counts, bundle["dataset"].b_n
    keep = eval_mask(len(s_all), None) if rows is None else rows
    D = {"bray_curtis": []}
    rich_sq = []
    rX, gX, rb, gb = [], [], [], []
    for b in batches:
        idx = np.flatnonzero((s_all.numpy() == b) & keep)
        counts_b = counts_all[idx]
        real_props = (counts_b / counts_b.sum(-1, keepdim=True)).numpy()

        # DRAW COUNT (changed 2026-09-13). This used to be m_draws, the same 30
        # that measure 1 uses -- but there M is replicates PER REAL SAMPLE
        # (40,200 draws on combined4) while here it was 30 draws for the entire
        # batch, against hundreds of real rows. An energy statistic and an H^2
        # estimated from 30 generated points carry far more variance than the
        # differences the sweep is trying to resolve. Now: as many generated
        # rows as the batch has real ones, floored at gen_floor.
        n_gen = max(len(idx), gen_floor)
        _, gen_counts = model.generate(batch_id=b, n=n_gen, mode="prior", return_counts=True)
        gen_props = (gen_counts / gen_counts.sum(-1, keepdim=True)).numpy()

        for name, fn in DISTANCES.items():
            D[name].append(energy_distance(real_props, gen_props, fn, cap_per_batch, rng))
        rich_sq.append((richness(real_props).mean() - richness(gen_props).mean()) ** 2)

        # BALANCED pairing for H^2 -- see the note below on why size matters.
        # H^2 is defined against the mixture (P+Q)/2, which run_rdr realises as
        # the unweighted real-union-generated pool. With m_draws=30 against a
        # 1,340-row batch the pool is 91% real, the mixture is ~P, and H^2
        # collapses toward 0 no matter how bad the model is: this run scored
        # 0.0002 that way against score_zoo's 0.2001 on the same checkpoint.
        # The energy statistic above is unaffected (it caps both sides itself),
        # so it keeps its m_draws draws and every previously written
        # gen_bray_curtis stays reproducible.
        # H^2 is defined against the mixture (P+Q)/2, which run_rdr realises as
        # the unweighted real-union-generated pool. An unbalanced pool tilts the
        # mixture toward whichever side is larger and biases H^2: with the old
        # 30 draws against a 335-row batch the pool was 91% real, the mixture
        # was ~P, and this run scored 0.0002 where score_zoo scores it 0.2001.
        # Now the two sides are matched, so no reweighting is needed.
        n_h2 = min(len(real_props), len(gen_props), RDR_CAP_PER_BATCH)
        if n_h2 >= 6:
            ri = (rng.choice(len(real_props), n_h2, replace=False)
                  if len(real_props) > n_h2 else np.arange(len(real_props)))
            gi = (rng.choice(len(gen_props), n_h2, replace=False)
                  if len(gen_props) > n_h2 else np.arange(len(gen_props)))
            rX.append(real_props[ri]); rb.append(np.full(n_h2, b))
            gX.append(gen_props[gi]);  gb.append(np.full(n_h2, b))
    gen_rich_sq = float(np.mean(rich_sq))
    gen_h2 = (_hellinger2_equal_batch(np.concatenate(rX), np.concatenate(gX),
                                      np.concatenate(rb), np.concatenate(gb),
                                      RNG_SEED)
              if rX else float("nan"))
    return {
        "gen_hellinger2_equal_batch": gen_h2,
        "gen_bray_curtis": float(np.mean(D["bray_curtis"])),
        "gen_richness_sq": gen_rich_sq,
        # root of the mean squared difference of BATCH MEAN richness, in taxa
        "gen_richness_rmse": float(np.sqrt(gen_rich_sq)),
    }


# ── measure 3: batch predictability (u vs z) ────────────────────────────────

def batch_predictability(model, bundle, max_probe_n: int = 0, rng=None,
                         rows=None) -> dict:
    """Measure 3, on a STRATIFIED subsample when the cohort is large.

    ``max_probe_n`` caps the rows fed to the cross-validated classifier. The
    subsample is stratified by batch (every level keeps the same share, and at
    least ``k`` rows so the StratifiedKFold below is still well-defined), so the
    balanced accuracy stays comparable with an uncapped run while a 100k-row,
    213-level cohort stops costing more than the model it is probing. 0 = no cap.

    ``rows`` (boolean mask) restricts the probe to those rows before any cap.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler

    counts, s = bundle["dataset"].counts, bundle["dataset"].b_n
    s_full = s.numpy()
    # sel indexes the FULL cohort: measure 4 indexes metadata with it. With
    # rows=None it is every row, exactly as before.
    sel = np.flatnonzero(eval_mask(len(s_full), None) if rows is None else rows)
    if max_probe_n and len(sel) > max_probe_n:
        rng = rng or np.random.default_rng(RNG_SEED)
        keep, frac = [], max_probe_n / len(sel)
        for b in np.unique(s_full[sel]):
            idx = sel[s_full[sel] == b]
            take = min(len(idx), max(5, int(round(len(idx) * frac))))
            keep.append(rng.choice(idx, take, replace=False))
        sel = np.sort(np.concatenate(keep))
    if len(sel) != len(s_full):
        counts, s = counts[sel], s[sel]
    s_np = s_full[sel]
    with torch.no_grad():
        u = model.encode_u(counts, s).numpy()
        h = model._enc_hidden(counts, s)
        mu = model.enc_mu(h)
        z = model._apply_uz(mu, s, h=h, posterior=True).numpy()

    from sklearn.pipeline import make_pipeline

    def probe(X, y):
        """Balanced accuracy of a cross-validated logistic probe.

        The scaler is INSIDE the pipeline (fixed 2026-09-11). It used to be
        fitted on the full matrix before cross_val_predict, which leaks each
        fold's test-set mean and variance into its own training -- so the
        reported accuracies were not fully held out. Flagged by the 2026-09-08
        audit; every score written before this date carries the leak.
        """
        cls, cnt = np.unique(y, return_counts=True)
        if len(cls) < 2:
            return None                 # constant target: nothing to predict
        kk = max(2, min(5, int(cnt.min())))
        cv = StratifiedKFold(n_splits=kk, shuffle=True, random_state=RNG_SEED)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        try:
            pred = cross_val_predict(pipe, X, y, cv=cv)
        except ValueError as e:
            # A level with a single row (e.g. one 'senior' among adults in a
            # single-study test set) leaves a training fold with one class.
            # That used to abort the whole score file; skip the probe instead.
            if "at least 2 classes" not in str(e):
                raise
            return None
        return float(balanced_accuracy_score(y, pred)), 1.0 / len(cls), len(cls)

    out = {}
    for name, X in (("u", u), ("z", z)):
        r = probe(X, s_np)
        out[f"acc_{name}"] = r[0] if r else float("nan")

    # ── the RAW-DATA ceiling (added 2026-09-13) ──────────────────────────────
    # acc_u was previously read against CHANCE, and chance is the wrong
    # reference. Batch and biology are confounded in every cohort here -- a
    # study recruits one country, one clinic, one age band -- so a u that
    # correctly preserves biology STILL predicts study above chance, through
    # the biology. Against chance that is indistinguishable from leakage.
    #
    # acc_x probes the SAME classifier on the real CLR compositions, i.e. the
    # batch signal actually present in the data before any model touched it.
    # That is the ceiling, and the interpretable quantity is the fraction of it
    # that survives into u:
    #
    #     batch_retained_u = (acc_u - chance) / (acc_x - chance)
    #
    # 0 means u carries none of the batch signal the data had; 1 means it
    # carries all of it. This does NOT resolve the confound -- the residual may
    # still be study-linked biology -- but it bounds the claim, which reading
    # against chance cannot do.
    # `counts` is the real observed data, already carrying the same `sel`
    # subsample as u and z, so the three probes see identical rows.
    cn = counts.numpy().astype(np.float64)
    cn = cn / np.clip(cn.sum(axis=1, keepdims=True), 1e-12, None)
    xc = np.log(np.clip(cn, 1e-6, None))
    xc = xc - xc.mean(axis=1, keepdims=True)              # CLR
    r = probe(xc, s_np)
    out["acc_x"] = r[0] if r else float("nan")

    out["batch_correction_successful"] = out["acc_u"] < out["acc_z"]
    out["n_batches"] = int(bundle["n_batches"])
    out["chance"] = 1.0 / int(bundle["n_batches"])
    out["n_probe"] = int(len(s_np))
    head = out["acc_x"] - out["chance"]
    if head > 1e-9:
        out["batch_retained_u"] = (out["acc_u"] - out["chance"]) / head
        out["batch_retained_z"] = (out["acc_z"] - out["chance"]) / head

    # ── measure 4: PHENOTYPE RETENTION ───────────────────────────────────────
    # Low batch predictability alone does NOT establish batch correction: a
    # representation can lose batch AND biology, and acc_u at chance looks
    # identical either way. This probes the SAME u and z, on the SAME rows, for
    # host phenotype. The claim "u is batch-corrected" needs acc_u near chance
    # for BATCH and materially above chance for PHENOTYPE; the two together are
    # what separate correction from information loss.
    #
    # Phenotype is metadata the model never conditioned on (the conditioning
    # contract), so any signal here is inherited from the composition.
    # A column with <2 levels in this cohort is skipped, not scored: disease is
    # constant on healthy_nonnewborn by construction (everyone is healthy), and
    # scoring it would report a meaningless number rather than an absent one.
    md = bundle.get("metadata")
    if md is not None and hasattr(md, "columns"):
        sub = md.iloc[sel] if len(md) == len(bundle["dataset"].b_n) else md
        for col in ("disease", "age_category", "gender"):
            if col not in sub.columns:
                continue
            y = sub[col].astype("object").to_numpy()
            ok = np.array([v is not None and v == v and str(v) != "nan"
                           for v in y])
            if ok.sum() < 20:
                continue
            for name, X in (("u", u), ("z", z)):
                r = probe(X[ok], y[ok].astype(str))
                if r is None:
                    out[f"phe_{col}_levels"] = 1
                    break
                acc, chance, nlev = r
                out[f"phe_{col}_acc_{name}"] = acc
                out[f"phe_{col}_chance"] = chance
                out[f"phe_{col}_levels"] = nlev
                out[f"phe_{col}_n"] = int(ok.sum())
    return out


# ── driver ───────────────────────────────────────────────────────────────────

def score_run(run_dir: Path, bundle_cache: dict, args, log) -> dict | None:
    ckpt = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
    model_type = ckpt.get("model_type", ckpt["config"].get("model", "tree"))
    if model_type not in ACTIVE_MODEL_TYPES:
        log.info(f"skip {run_dir.name}: model_type={model_type!r} has no u/z posterior")
        return None
    cfg = ckpt["config"]
    # Key the cache on the keys load_bundle actually READS, not on the whole
    # config: a sweep varies model/uz_type/psi_cov/enc_cov, none of which change
    # the data, so keying on the full config rebuilt the bundle for every single
    # run -- one two-pass scan of HMC's 168k x 4,680 table per scored run.
    sig = bundle_signature(cfg)
    if sig not in bundle_cache:
        log.info(f"building bundle for {run_dir.name} (cache miss)")
        bundle_cache[sig] = load_bundle(cfg, ROOT)
    bundle = bundle_cache[sig]
    # A holdout checkpoint is rebuilt from its training bundle and scored on
    # its verified test rows only; anything else on the full cohort.
    model_bundle, test_idx = eval_view(ckpt, bundle)
    if test_idx is None and args.require_holdout:
        raise ValueError(f"{run_dir}: no holdout split in the checkpoint, and "
                         "--require-holdout scores test rows only")
    if (test_idx is not None) != _is_holdout_run(run_dir):
        # main() chose the output name from holdout_split.json; a checkpoint
        # that disagrees would write test scores under the full-cohort name.
        raise ValueError(f"{run_dir}: holdout_split.json and the checkpoint disagree "
                         "about whether this run has a test split")
    rows = None if test_idx is None else eval_mask(len(bundle["dataset"].b_n), test_idx)
    model = build_model(ckpt, model_bundle, device="cpu")
    model.set_tail_temperature(args.tail_temp, args.tail_cutoff)
    model.eval()
    # Reset BOTH RNGs per run. The 2026-09-08 audit found the scorer did not do
    # this, so a run's score depended on how many runs the same process had
    # already scored -- sharding a sweep differently changed the numbers.
    torch.manual_seed(RNG_SEED)

    s_np = bundle["dataset"].b_n.numpy()
    counts = np.bincount(s_np if rows is None else s_np[rows])
    batches = [b for b in range(len(counts)) if counts[b] >= args.min_batch_n]
    if not batches:
        log.info(f"skip {run_dir.name}: no batch has >= {args.min_batch_n} samples")
        return None

    rng = np.random.default_rng(RNG_SEED)
    result = {"run_name": run_dir.name, "run_dir": str(run_dir), "model": model_type,
             "loss_mode": cfg.get("loss_mode"), "n_batches_scored": len(batches),
             # Sampling provenance, recorded because the audit found scores were
             # not reproducible without it. A score is only comparable with
             # another carrying the SAME five values.
             "eval_seed": RNG_SEED, "m_draws": args.m_draws,
             "gen_floor": args.gen_floor,
             "cap_per_batch": args.cap_per_batch,
             "tail_temp": float(args.tail_temp),
             "h2_fitted": not SKIP_H2,
             "tail_cutoff": float(args.tail_cutoff)}
    if rows is not None:
        hold = ckpt["holdout"]
        result.update({"eval_split": "test", "holdout_test_frac": hold["test_frac"],
                       "holdout_seed": hold["seed"],
                       "train_seed": cfg.get("train_seed", cfg.get("seed")),
                       "n_eval_rows": int(rows.sum()), "min_batch_n": args.min_batch_n,
                       "n_batches_total": int(bundle["n_batches"])})
    result.update(ground_truth_eval(model, bundle, batches, args.m_draws,
                                    args.cap_per_batch, rng, rows=rows))
    result.update(generative_fidelity(model, bundle, batches, args.m_draws,
                                      args.cap_per_batch, rng,
                                      gen_floor=args.gen_floor, rows=rows))
    if not getattr(args,'skip_probes',False):
        result.update(batch_predictability(model,bundle,args.max_probe_n,rng,rows=rows))
    else:result['classifier_probes_skipped']=True
    return result


def score_name(stem: str, holdout: bool, temp: float, cutoff: float) -> str:
    """<stem>[_test][_T<t>_c<c>].json. T=1 full-cohort scores keep the
    historical name, so nothing already on disk moves."""
    tail = "" if temp == 1.0 else f"_T{temp:g}_c{cutoff:g}"
    return f"{stem}{'_test' if holdout else ''}{tail}.json"


def _is_holdout_run(run_dir: Path) -> bool:
    """Cheap, checkpoint-free: train_treevae writes holdout_split.json exactly
    when the checkpoint carries a split."""
    return (run_dir / "holdout_split.json").exists()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", help="single trained run directory")
    src.add_argument("--manifest",
                     help="TSV of run_dir/bundle/config/tags (thesis_runs.tsv, "
                          "holdout_runs.tsv); --shard is then cost-balanced")
    src.add_argument("--cohorts",
                     help="comma-separated <runs-root>/<cohort>/ names, or 'all' "
                          "for every cohort directory under --runs-root")
    p.add_argument("--runs-root", default="outputs/sec331",
                   help="tree of trained runs to score. Defaults to "
                        "outputs/sec331; the other sweeps are outputs/sec331_pln "
                        "and outputs/sec331_rootdepth. outputs/gold is NOT a "
                        "default -- pass it explicitly if you ever want it.")
    p.add_argument("--tags", default="",
                   help="--manifest only: score runs carrying any of these tags "
                        "(default: every non-temperature tag)")
    p.add_argument("--out-dir", default="outputs/_paper_metrics",
                   help="--manifest only: where the scoreboard CSVs go")
    p.add_argument("--require-holdout", action="store_true",
                   help="refuse (FAILED) any run whose checkpoint has no holdout "
                        "split, so a sweep is scored on test rows only")
    p.add_argument("--out-csv", default=None,
                   help="scoreboard path (default <runs-root>/"
                        "_paper_metrics_scoreboard.csv)")
    p.add_argument("--shard", default=None, metavar="i/n",
                   help="score only shard i of n (0-indexed) of the run list, so "
                        "one cohort's runs can be split across array tasks. Each "
                        "shard writes its own CSV; concatenate afterwards.")
    p.add_argument("--max-probe-n", type=int, default=20_000,
                   help="cap on the rows fed to measure 3's classifier "
                        "(stratified by batch; 0 = no cap)")
    p.add_argument("--name-filter", default="", help="substring filter on run name")
    p.add_argument("--name-regex", default="",
                   help="full-match regular expression for run-directory names; "
                        "applied after --name-filter")
    p.add_argument("--m-draws", type=int, default=30,
                  help="M: posterior reconstructions per real sample, and prior "
                       "draws per batch")
    p.add_argument("--gen-floor", type=int, default=200,
                   help="measure 2 draws max(batch size, this) prior samples "
                        "per batch. Separate from --m-draws because that one is "
                        "replicates PER REAL SAMPLE (measure 1) while this is "
                        "the whole generated cloud for the batch.")
    p.add_argument("--cap-per-batch", type=int, default=500,
                  help="subsample cap for O(n^2)/O(n*M) distance terms. Raised "
                       "from 200 on 2026-09-13: capping at 200 would discard "
                       "most of the larger generated cloud --gen-floor now "
                       "produces, leaving the energy statistic no better off.")
    p.add_argument("--min-batch-n", type=int, default=20,
                   help="score a batch with at least this many EVALUATED rows "
                        "(test rows for a holdout run). The holdout sweep passes "
                        "15: every study has >= 50 rows, so 30%% keeps >= 15.")
    p.add_argument("--no-h2", action="store_true",
                   help="skip the RDR squared-Hellinger fit; Bray-Curtis and "
                        "richness are still computed and the h2 keys are "
                        "written as NaN (h2_fitted=false). ~10%% cheaper per "
                        "run, so use it to drop the column, not for speed.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--tail-temp", type=float, default=1.0,
                   help="tail-only temperature applied to the GENERATED "
                        "composition at scoring time (treevae.tail_temp). 1.0 "
                        "= off, the exact identity. Needs no retraining: the "
                        "likelihood never sees it, so one checkpoint can be "
                        "scored at every setting.")
    p.add_argument("--tail-cutoff", type=float, default=1e-3,
                   help="probability cutoff c for --tail-temp")
    return p.parse_args()


def main():
    args = parse_args()
    global SKIP_H2
    SKIP_H2 = args.no_h2
    log, _ = setup_logging("evaluate_paper_metrics")
    log_context(log, args=vars(args))

    runs_root = ROOT / args.runs_root
    manifest = None
    if args.run_dir:
        run_dirs = [Path(args.run_dir)]
    elif args.manifest:
        import evaluate_cov_frobenius as ecf      # lazy: it imports this module
        manifest = ecf.select(ecf.read_manifest(ROOT / args.manifest), args.tags)
        ecf.check_tail_matches_tags(args.tags, args.tail_temp, args.tail_cutoff)
        run_dirs = [ROOT / r for r in manifest.sort_values(["bundle", "run_dir"])["run_dir"]]
    else:
        if args.cohorts.strip() == "all":
            cohorts = sorted(d.name for d in runs_root.iterdir()
                             if d.is_dir() and not d.name.startswith("_"))
            log.info(f"--cohorts all -> {cohorts}")
        else:
            cohorts = [c.strip() for c in args.cohorts.split(",")]
        run_dirs = []
        for coh in cohorts:
            coh_dir = runs_root / coh
            run_dirs.extend(sorted(q.parent for q in coh_dir.glob("*/best_model.pt")))
    if args.name_filter:
        run_dirs = [r for r in run_dirs if args.name_filter in r.name]
    if args.name_regex:
        try:
            name_re = re.compile(args.name_regex)
        except re.error as exc:
            raise SystemExit(f"invalid --name-regex: {exc}") from exc
        run_dirs = [r for r in run_dirs if name_re.fullmatch(r.name)]
    shard_tag = ""
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard {args.shard}: need 0 <= i < n")
        if manifest is not None:
            # bundle-ordered and cost-balanced, as the covariance/MMD scorers
            run_dirs = [ROOT / r for r in ecf.balanced_shard(manifest, i, n)["run_dir"]]
        else:
            # Contiguous slices, so runs of the same cohort land in the same
            # shard and share its bundle instead of every shard rebuilding it.
            run_dirs = sorted(run_dirs)
            per = -(-len(run_dirs) // n)
            run_dirs = run_dirs[i * per:(i + 1) * per]
        shard_tag = f"_shard{i}of{n}"
        log.info(f"shard {i}/{n}: {len(run_dirs)} of this root's runs")
    log.info(f"{len(run_dirs)} candidate run dirs under {runs_root}")

    bundle_cache: dict = {}
    rows, skipped, failed, untrained = [], [], [], []
    for i, rd in enumerate(run_dirs):
        # A temperature arm must NOT overwrite the baseline's score file.
        # T=1 keeps the historical name so nothing already on disk moves.
        out_path = rd / score_name("metrics_paper", _is_holdout_run(rd),
                                   args.tail_temp, args.tail_cutoff)
        if out_path.exists() and not args.overwrite:
            rows.append(json.loads(out_path.read_text())); continue
        # Not trained yet (e.g. still running or timed out): leave it for a later
        # pass instead of logging a FAILED traceback and failing the shard.
        if not (rd / "best_model.pt").exists():
            untrained.append(rd.name); continue
        try:
            result = score_run(rd, bundle_cache, args, log)
        except Exception as e:
            log.exception(f"[{i}/{len(run_dirs)}] FAILED {rd.name}: {e}")
            failed.append((rd.name, str(e))); continue
        if result is None:
            skipped.append(rd.name); continue
        out_path.write_text(json.dumps(result, indent=2))
        rows.append(result)
        log.info(f"[{i}/{len(run_dirs)}] {rd.name}  "
                 f"gt_bray_curtis={result['gt_bray_curtis']:.4f}  "
                 f"gen_bray_curtis={result['gen_bray_curtis']:.4f}  "
                 f"acc_u={result['acc_u']:.3f}  acc_z={result['acc_z']:.3f}")

    if rows:
        df = pd.DataFrame(rows)
        # The tail tag MUST be in the CSV name, not just the per-run JSON name.
        # Temperature arms are submitted as concurrent arrays over the same
        # runs_root; without it every arm writes the same
        # _paper_metrics_scoreboard_shard<i>of<n>.csv and the last writer wins,
        # silently mixing arms. T=1 keeps the historical name.
        tail_tag = ("" if args.tail_temp == 1.0
                    else f"_T{args.tail_temp:g}_c{args.tail_cutoff:g}")
        if args.require_holdout:
            tail_tag = "_test" + tail_tag
        base = ROOT / args.out_dir if manifest is not None else runs_root
        out_csv = (Path(args.out_csv) if args.out_csv
                   else base / f"_paper_metrics_scoreboard{tail_tag}{shard_tag}.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        if out_csv.exists() and not args.overwrite:
            df = pd.concat([pd.read_csv(out_csv), df]).drop_duplicates("run_dir", keep="last")
        df.to_csv(out_csv, index=False)
        log.info(f"wrote {out_csv}  ({len(df)} rows)")
    log.info(f"done: {len(rows)} scored, {len(skipped)} skipped, {len(failed)} failed")
    if untrained:
        log.info(f"{len(untrained)} not trained yet (no best_model.pt), left for a later "
                 f"pass: {', '.join(untrained[:10])}{' ...' if len(untrained) > 10 else ''}")
    for name, e in failed:
        log.info(f"  FAILED {name}: {e}")


if __name__ == "__main__":
    main()

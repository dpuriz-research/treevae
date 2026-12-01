#!/usr/bin/env python
"""The held-out test split (treevae.holdout) and the scorers' use of it.

[1] the split: disjoint, exhaustive, round(test_frac * N_b) test rows in every
    batch and at least one training row; deterministic per seed, different
    across seeds; invariant to the bundle's row order; one batch's split does
    not depend on which other batches exist
[2] the training bundle holds training rows only, and what the model is BUILT
    from is train-only: gate tables, the real-depth pool (inverted exactly),
    and the VampPrior pseudo-inputs
[3] eval_view: a legacy checkpoint scores the full cohort; a holdout one gets
    its training bundle and verified test rows; a bundle whose rows or sample
    ids drifted since training is refused
[4] every scorer reads TEST rows only: measure 1's reconstruction targets,
    measure 2's and the covariance scorer's reference samples, measure 3's
    probe rows, and the MMD bandwidth
[5] in holdout mode the covariance scorer still replays measure 1's rows and
    reconstructions exactly
[6] rows=None is the full cohort, identical to an all-True mask
[7] the seed aggregator: mean, sd, share-of-seeds for booleans, and a refusal
    to average scores drawn under different provenance
"""
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "experiments")

import numpy as np
import pandas as pd
import torch

import evaluate_cov_frobenius as ecf
import evaluate_mmd as emmd
import evaluate_paper_metrics as epm
import holdout_aggregate as agg
from treevae.data import TreeVAEDataset, _batch_depth_pool
from treevae.dm import FlatDMVAE
from treevae.holdout import (HoldoutMismatch, bundle_split, eval_mask, eval_view,
                             row_depths, split_indices, split_meta,
                             training_bundle)
from treevae.loader import _vamp_kwargs

epm.SKIP_H2 = True
fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fail += 1


# ── a toy cohort: unequal batches, distinct real depths, unique sample ids ────
K, SIZES = 10, (50, 51, 57, 120, 300)
NB, N = len(SIZES), sum(SIZES)
torch.manual_seed(0)
b_n = torch.arange(NB).repeat_interleave(torch.tensor(SIZES))
props = torch.distributions.Dirichlet(torch.ones(K)).sample((N,))
depth = torch.arange(N, dtype=torch.float32) * 7 + 1000      # every row unique
counts = torch.stack([torch.distributions.Multinomial(int(d), probs=p).sample()
                      for d, p in zip(depth, props)])
depth = counts.sum(-1)
ids = np.array([f"S{i:05d}" for i in range(N)])
pool, pool_n = _batch_depth_pool(depth, b_n, NB)


def make_bundle(order=None):
    o = np.arange(N) if order is None else order
    ot = torch.as_tensor(o)
    p, pn = _batch_depth_pool(depth[ot], b_n[ot], NB)
    return {"dataset": TreeVAEDataset(counts[ot], props[ot], b_n[ot]),
            "b_n": b_n[ot], "n_batches": NB, "K": K,
            "metadata": pd.DataFrame({"x": np.arange(len(o))}, index=ids[o]),
            "batch_taxon_present": torch.ones(NB, K),
            "batch_taxon_prev": torch.ones(NB, K),
            "batch_depth_pool": p, "batch_depth_pool_n": pn}


bundle = make_bundle()
spec = {"test_frac": 0.3, "seed": 3}

# ── [1] ──────────────────────────────────────────────────────────────────────
tr, te, _ = bundle_split(bundle, spec)
per = np.bincount(b_n.numpy()[te], minlength=NB)
want = [min(int(np.floor(0.3 * n + 0.5)), n - 1) for n in SIZES]
check("[1] disjoint and exhaustive",
      len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == N)
check("[1] round(test_frac * N_b) per batch", per.tolist() == want, f"({per.tolist()})")
check("[1] every batch keeps training rows",
      (np.bincount(b_n.numpy()[tr], minlength=NB) > 0).all())
check("[1] smallest study (50 rows) keeps 15 test rows", per[0] == 15)
tr2, te2, _ = bundle_split(bundle, spec)
_, te3, _ = bundle_split(bundle, {"test_frac": 0.3, "seed": 4})
check("[1] deterministic per seed, different across seeds",
      np.array_equal(te, te2) and not np.array_equal(te, te3))
perm = np.random.default_rng(1).permutation(N)
_, te_p, _ = bundle_split(make_bundle(perm), spec)
check("[1] invariant to the bundle's row order",
      set(ids[perm][te_p]) == set(ids[te]))
keep = np.flatnonzero(b_n.numpy() != 1)
_, te_sub = split_indices(b_n.numpy()[keep], 0.3, 3, ids[keep])
check("[1] a batch's split ignores the other batches",
      set(ids[keep][te_sub]) == set(ids[te]) - set(ids[b_n.numpy() == 1]))

# ── [2] ──────────────────────────────────────────────────────────────────────
tb = training_bundle(bundle, tr)
check("[2] training rows only", len(tb["dataset"].b_n) == len(tr)
      and torch.equal(tb["dataset"].counts, counts[tr])
      and list(tb["metadata"].index) == list(ids[tr]))
pres = torch.zeros(NB, K).index_add_(0, b_n[tr], (props[tr] > 0).float())
check("[2] gate tables recomputed from training rows",
      torch.equal(tb["batch_taxon_present"], (pres > 0).float())
      and torch.allclose(tb["batch_taxon_prev"],
                         pres / torch.bincount(b_n[tr], minlength=NB).unsqueeze(1)))
check("[2] row_depths inverts the pool exactly", torch.equal(row_depths(bundle), depth))
pool_vals = {float(v) for b in range(NB)
             for v in tb["batch_depth_pool"][b, :int(tb["batch_depth_pool_n"][b])]}
check("[2] depth pool holds training depths only",
      pool_vals == {float(v) for v in depth[tr]}
      and not pool_vals & {float(v) for v in depth[te]})
vk = _vamp_kwargs({"n_pseudo": 40, "seed": 0}, tb)
rows_of = {tuple(r.tolist()): i for i, r in enumerate(counts)}
picked = {rows_of[tuple(r.tolist())] for r in vk["pseudo_counts"]}
check("[2] VampPrior pseudo-inputs drawn from training rows",
      picked <= set(tr.tolist()) and not picked & set(te.tolist()))
try:
    training_bundle(bundle, np.flatnonzero(b_n.numpy() != 2))
    check("[2] refuses a batch with no training rows", False)
except ValueError:
    check("[2] refuses a batch with no training rows", True)

# ── [3] ──────────────────────────────────────────────────────────────────────
meta = split_meta(bundle, spec, tr, te, ids)
mb, ti = eval_view({}, bundle)
check("[3] legacy checkpoint -> full cohort", mb is bundle and ti is None)
mb, ti = eval_view({"holdout": meta}, bundle)
check("[3] holdout checkpoint -> training bundle + its test rows",
      np.array_equal(ti, te) and len(mb["dataset"].b_n) == len(tr))
drift = make_bundle(); drift["metadata"] = drift["metadata"].rename(
    index={ids[te[0]]: "RENAMED"})
for name, bad in (("renamed sample", drift),
                  ("dropped row", {**make_bundle(np.arange(1, N)), "n_batches": NB})):
    try:
        eval_view({"holdout": meta}, bad)
        check(f"[3] refuses a drifted bundle ({name})", False)
    except (HoldoutMismatch, ValueError):
        check(f"[3] refuses a drifted bundle ({name})", True)

# ── [4]-[6] scorers ───────────────────────────────────────────────────────────
torch.manual_seed(1)
model = FlatDMVAE(K=K, n_batches=NB, latent_dim=3, hidden=8, n_layers=1,
                  count_depth=2000, zero_inflated=False).eval()
mask = eval_mask(N, te)
batches = list(range(NB))
test_rows = {tuple(r.tolist()) for r in counts[te]}
seen = []
orig = model.reconstruct_predictive


def spy(*a, **k):
    seen.append(a[0].clone())
    return orig(*a, **k)


model.reconstruct_predictive = spy
torch.manual_seed(epm.RNG_SEED)
epm.ground_truth_eval(model, bundle, batches, 2, 40,
                      np.random.default_rng(epm.RNG_SEED), rows=mask)
targets = [tuple(r.tolist()) for x in seen for r in x]
check("[4] measure 1 reconstructs test rows only",
      len(targets) > 0 and set(targets) <= test_rows)
model.reconstruct_predictive = orig
prior = ecf.prior_terms(model, bundle, batches, 30, rows=mask)
check("[4] measure 2 / covariance reference = the batch's test rows",
      [r["n_real"] for r in prior] == per.tolist())
bp = epm.batch_predictability(model, bundle, 0, rows=mask)
check("[4] measure 3 probes test rows only", bp["n_probe"] == len(te))
g_test = emmd.bandwidths(bundle, batches, mask)
sub = make_bundle(np.sort(te))
check("[4] MMD bandwidth from test rows only",
      g_test == emmd.bandwidths(sub, batches))

seen_e, seen_c = [], []
for store in (seen_e, seen_c):
    def rec(*a, _s=store, **k):
        out = orig(*a, **k)
        _s.append((a[0].clone(), out.clone()))
        return out
    model.reconstruct_predictive = rec
    if store is seen_e:
        torch.manual_seed(epm.RNG_SEED)
        epm.ground_truth_eval(model, bundle, batches, 2, 40,
                              np.random.default_rng(epm.RNG_SEED), rows=mask)
    else:
        ecf.posterior_terms(model, bundle, batches, 2, 40, rows=mask)
model.reconstruct_predictive = orig
check("[5] holdout mode: covariance scorer replays measure 1",
      len(seen_e) == len(seen_c) == NB and all(
          torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
          for a, b in zip(seen_e, seen_c)))

outs = []
for rows in (None, np.ones(N, dtype=bool)):
    torch.manual_seed(epm.RNG_SEED)
    r = epm.ground_truth_eval(model, bundle, batches, 2, 40,
                              np.random.default_rng(epm.RNG_SEED), rows=rows)
    r.update(epm.batch_predictability(model, bundle, 200,
                                      np.random.default_rng(0), rows=rows))
    outs.append(r)
same = outs[0].keys() == outs[1].keys() and all(
    a == b or (isinstance(a, float) and np.isnan(a) and np.isnan(b))  # h2 skipped: NaN
    for a, b in ((outs[0][k], outs[1][k]) for k in outs[0]))
check("[6] rows=None == all-True mask", same)

# ── [7] ──────────────────────────────────────────────────────────────────────
prov = {"eval_seed": 0, "m_draws": 30, "cap_per_batch": 500, "tail_temp": 1.0,
        "tail_cutoff": 0.001, "eval_split": "test"}
rows = [{**prov, "gen_bray_curtis": v, "batch_correction_successful": ok,
         "run_dir": f"r{i}", "holdout_seed": i}
        for i, (v, ok) in enumerate(((0.1, True), (0.2, True), (0.3, False)))]
m = agg.combine(rows, [0, 1, 2], "t")
check("[7] mean / sd / boolean share",
      np.isclose(m["gen_bray_curtis"], 0.2) and np.isclose(m["gen_bray_curtis_sd"], 0.1)
      and np.isclose(m["batch_correction_successful"], 2 / 3)
      and m["n_seeds"] == 3 and "run_dir" not in m and m["m_draws"] == 30)
try:
    agg.combine([rows[0], {**rows[1], "m_draws": 10}], [0, 1], "t")
    check("[7] refuses mixed provenance", False)
except SystemExit:
    check("[7] refuses mixed provenance", True)

print("FAILED" if fail else "all passed", f"({fail} failures)")
sys.exit(1 if fail else 0)

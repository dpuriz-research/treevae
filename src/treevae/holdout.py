"""Held-out test split, shared by training and every scorer.

A config opts in with

    "holdout": {"test_frac": 0.3, "seed": <int>}

and the run then trains on the remaining rows only (the early-stopping
validation split is carved out of THOSE, by ``val_frac`` as before) and is
scored on the test rows only. A config without the key is unaffected: every
function here is a no-op for it, so existing runs train and score exactly as
before.

The split is STRATIFIED BY BATCH: every study keeps round(test_frac * N_b) of
its own rows for test. That is required, not a nicety. The model learns a
context token per study, so a study absent from training cannot be generated
at all, and every score is an equal-weight mean over studies, so each study
needs test rows of its own. Within a study the rows are ordered by sample id
before the seeded permutation, so the test set is a function of (sample ids,
study, seed, test_frac) alone and does not move if the bundle's row order does.
The permutation is seeded per study, so one study's split does not depend on
which other studies the cohort contains.

The test indices are stored in the checkpoint at training time and re-derived
at scoring time; ``eval_view`` refuses to score if the two disagree or the
sample ids behind them changed, which is the failure a silently re-filtered
bundle would otherwise produce.

What the model is BUILT from is train-only as well. ``training_bundle`` swaps
in a dataset of the training rows and recomputes the per-study tables the
constructors read -- taxon presence/prevalence (the zero-inflation gates) and
the real-depth pool generation bootstraps N from -- so neither VampPrior
pseudo-inputs, nor generated depths, nor a gate table ever see a test row.
Deliberately NOT recomputed: the taxon set (15% prevalence filter) and the
pruned tree. Both are unsupervised preprocessing that define the feature space;
refitting them per seed would give every seed a different K and make the
seeds' scores incomparable.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

#: Bump if the split algorithm changes; stored in every checkpoint.
SPLIT_VERSION = 1


class HoldoutMismatch(RuntimeError):
    """The bundle at scoring time does not reproduce the training-time split."""


def holdout_spec(cfg: dict) -> dict | None:
    """The validated ``cfg["holdout"]`` block, or None when the run has none."""
    spec = cfg.get("holdout")
    if not spec:
        return None
    frac = float(spec["test_frac"])
    if not 0.0 < frac < 1.0:
        raise ValueError(f"holdout.test_frac must be in (0, 1), got {frac}")
    return {"test_frac": frac, "seed": int(spec["seed"])}


def _sample_ids(bundle: dict, n: int):
    md = bundle.get("metadata")
    if md is None or not hasattr(md, "index") or len(md) != n:
        return None
    ids = np.asarray([str(x) for x in md.index])
    if len(set(ids)) != n:
        raise ValueError("holdout: bundle metadata index is not a unique sample id")
    return ids


def split_indices(b_n, test_frac: float, seed: int, ids=None):
    """(train_idx, test_idx), sorted int64 arrays, stratified by batch.

    Each batch with N_b rows sends floor(test_frac * N_b + 0.5) of them to
    test, capped at N_b - 1 so every batch keeps a training row.
    """
    b = np.asarray(b_n).astype(np.int64)
    n = len(b)
    if ids is not None:
        ids = np.asarray(ids)
        if len(ids) != n:
            raise ValueError(f"holdout: {len(ids)} ids for {n} rows")
    test = []
    for lvl in np.unique(b):
        rows = np.flatnonzero(b == lvl)
        if ids is not None:
            rows = rows[np.argsort(ids[rows], kind="stable")]
        n_test = min(int(np.floor(test_frac * len(rows) + 0.5)), len(rows) - 1)
        rng = np.random.default_rng([int(seed), int(lvl)])
        test.append(rows[rng.permutation(len(rows))[:n_test]])
    test_idx = np.sort(np.concatenate(test)) if test else np.zeros(0, np.int64)
    train_idx = np.setdiff1d(np.arange(n), test_idx)
    return train_idx.astype(np.int64), test_idx.astype(np.int64)


def ids_digest(ids, rows) -> str | None:
    if ids is None:
        return None
    return hashlib.sha1("\n".join(sorted(ids[rows])).encode()).hexdigest()


def bundle_split(bundle: dict, spec: dict):
    """(train_idx, test_idx, ids) for ``bundle`` under ``spec``."""
    b_n = bundle["dataset"].b_n
    ids = _sample_ids(bundle, len(b_n))
    train_idx, test_idx = split_indices(b_n.numpy(), spec["test_frac"],
                                        spec["seed"], ids)
    return train_idx, test_idx, ids


def split_meta(bundle: dict, spec: dict, train_idx, test_idx, ids) -> dict:
    """What a checkpoint records, so the scorer can verify the split."""
    b = bundle["dataset"].b_n.numpy()
    nb = int(bundle["n_batches"])
    return {"split_version": SPLIT_VERSION, **spec,
            "n_rows": int(len(b)), "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_test_per_batch": np.bincount(b[test_idx], minlength=nb).tolist(),
            "test_ids_sha1": ids_digest(ids, test_idx),
            "test_idx": torch.as_tensor(test_idx, dtype=torch.long)}


def row_depths(bundle: dict) -> torch.Tensor:
    """Each row's real depth, read back out of the per-batch pool.

    ``_batch_depth_pool`` stores batch b's depths in row order, so row i of
    batch b is pool[b, rank of i within b]; this inverts that exactly.
    """
    pool, pool_n = bundle["batch_depth_pool"], bundle["batch_depth_pool_n"]
    ds = bundle["dataset"]
    depth = torch.zeros(len(ds.b_n), dtype=pool.dtype)
    for lvl in range(int(bundle["n_batches"])):
        rows = torch.nonzero(ds.b_n == lvl).squeeze(1)
        if len(rows) != int(pool_n[lvl]):
            raise ValueError(f"holdout: batch {lvl} has {len(rows)} rows but a "
                             f"depth pool of {int(pool_n[lvl])}")
        depth[rows] = pool[lvl, :len(rows)]
    total = ds.counts.sum(-1).to(depth.dtype)
    if not torch.allclose(depth, total, rtol=1e-4, atol=1.0):
        raise ValueError("holdout: the depth pool does not match the row totals")
    return depth


def training_bundle(bundle: dict, train_idx) -> dict:
    """A shallow copy of ``bundle`` that holds only the training rows, with the
    per-batch tables the model constructors read recomputed from them."""
    from .data import (TreeVAEDataset, _batch_depth_pool, _batch_taxon_present,
                       _batch_taxon_prevalence)
    rows = np.asarray(train_idx, dtype=np.int64)
    idx = torch.as_tensor(rows, dtype=torch.long)
    ds, n, nb = bundle["dataset"], len(bundle["dataset"].b_n), int(bundle["n_batches"])
    sub = TreeVAEDataset(ds.counts[idx], ds.props[idx], ds.b_n[idx],
                         ds.s_n[idx], ds.subj[idx])
    missing = np.flatnonzero(np.bincount(sub.b_n.numpy(), minlength=nb) == 0)
    if len(missing):
        raise ValueError(f"holdout: batches {missing.tolist()} have no training rows")
    out = dict(bundle)
    out["dataset"] = sub
    for key in ("b_n", "s_n", "subj_n"):
        v = bundle.get(key)
        if isinstance(v, torch.Tensor) and len(v) == n:
            out[key] = v[idx]
    md = bundle.get("metadata")
    if md is not None and hasattr(md, "iloc") and len(md) == n:
        out["metadata"] = md.iloc[rows]
    out["batch_taxon_present"] = _batch_taxon_present(sub.props, sub.b_n, nb)
    out["batch_taxon_prev"] = _batch_taxon_prevalence(sub.props, sub.b_n, nb)
    if bundle.get("batch_depth_pool") is not None:
        out["batch_depth_pool"], out["batch_depth_pool_n"] = _batch_depth_pool(
            row_depths(bundle)[idx], sub.b_n, nb)
    return out


def eval_view(ckpt: dict, bundle: dict):
    """(model_bundle, test_idx) for scoring a checkpoint.

    A holdout checkpoint gets the training bundle (so the rebuilt model's
    depth pool and gate tables are the ones it trained with) and its verified
    test rows. Any other checkpoint gets (bundle, None): the full cohort, as
    before.
    """
    meta = ckpt.get("holdout")
    if meta is None:
        return bundle, None
    spec = {"test_frac": float(meta["test_frac"]), "seed": int(meta["seed"])}
    if int(meta.get("split_version", 0)) != SPLIT_VERSION:
        raise HoldoutMismatch(f"checkpoint split_version {meta.get('split_version')} "
                              f"!= {SPLIT_VERSION}")
    train_idx, test_idx, ids = bundle_split(bundle, spec)
    stored = np.asarray(meta["test_idx"], dtype=np.int64)
    if int(meta["n_rows"]) != len(bundle["dataset"].b_n) or not np.array_equal(
            stored, test_idx):
        raise HoldoutMismatch(
            f"the bundle has {len(bundle['dataset'].b_n)} rows and a test split "
            f"of {len(test_idx)}; the checkpoint trained against {meta['n_rows']} "
            f"rows and {len(stored)} test rows. The cohort definition changed "
            "since training -- rebuild the bundle from the run's own config.")
    if meta.get("test_ids_sha1") != ids_digest(ids, test_idx):
        raise HoldoutMismatch("the test rows' sample ids differ from training's")
    return training_bundle(bundle, train_idx), test_idx


def eval_mask(n: int, test_idx) -> np.ndarray:
    """Boolean row mask: the test rows, or every row when test_idx is None."""
    if test_idx is None:
        return np.ones(n, dtype=bool)
    mask = np.zeros(n, dtype=bool)
    mask[np.asarray(test_idx, dtype=np.int64)] = True
    return mask

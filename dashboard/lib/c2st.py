"""Classifier two-sample test (C2ST) helpers for the dashboard.

An MLP-based generalization of the logistic-regression C2ST already used in
``experiments/evaluate_suite.py`` / ``experiments/disease_baseline_c2st.py``
(real-vs-generated fidelity), with a user-configurable architecture so the
dashboard can also probe distinguishability by disease/batch/other metadata —
not just real-vs-generated. Operates on CLR-transformed proportions (see
``diversity.clr``); a classifier that can't tell two groups apart (AUC~0.5)
means the taxonomic composition carries no detectable signal for that split.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

try:
    from sklearn.metrics import (accuracy_score, confusion_matrix, roc_auc_score,
                                 roc_curve)
    from sklearn.model_selection import StratifiedKFold
    from sklearn.neural_network import MLPClassifier
except Exception:                                            # pragma: no cover
    MLPClassifier = None


# Default architectures tuned to dashboard C2ST workloads. These are intentionally
# substantial because the dashboard usually balances to hundreds of samples per
# selected class, and the goal is to detect signal in CLR/taxon space rather
# than keep the classifier near a logistic-regression baseline.
DEFAULT_ARCH = {
    "cmd": dict(hidden_layer_sizes=(256, 128, 64), activation="relu", alpha=5e-4,
                learning_rate_init=1e-3, max_iter=500, early_stopping=True),
    "hmc": dict(hidden_layer_sizes=(192, 96, 48), activation="relu", alpha=8e-4,
                learning_rate_init=1e-3, max_iter=500, early_stopping=True),
}


def default_arch(source: str) -> dict:
    return dict(DEFAULT_ARCH.get(source, DEFAULT_ARCH["cmd"]))


def adaptive_arch(source: str, n_samples: int | None = None,
                  n_features: int | None = None, n_classes: int = 2) -> dict:
    """Like :func:`default_arch`, but scaled to the CURRENT comparison's shape
    instead of always returning the source's fixed full-cohort preset.

    ``n_samples`` is the balanced per-class count used by ``run_c2st_multi``.
    The effective training set has ``n_samples * n_classes`` rows, so a
    4-class comparison with 250 samples/class should get a larger default than
    a 2-class comparison with 250 samples/class. The schedule is stepwise on
    purpose: it gives predictable, readable defaults and treats "hundreds of
    rows" as enough to use a deeper/wider MLP.

    ``n_features`` also nudges capacity upward for high-dimensional CLR taxa
    inputs, while latent-space C2STs stay a little smaller.

    Falls back to exactly :func:`default_arch`'s value when ``n_samples`` or
    ``n_features`` is ``None`` (e.g. a call site that hasn't computed the
    comparison's shape yet), so existing callers are unaffected until
    updated.
    """
    base = default_arch(source)
    if n_samples is None or n_features is None:
        return base
    per_class = max(1, int(n_samples))
    n_classes = max(2, int(n_classes))
    total = per_class * n_classes
    n_features = max(1, int(n_features))

    if total < 100:
        hidden, alpha_scale = (64, 32), 6.0
    elif total < 300:
        hidden, alpha_scale = (128, 64, 32), 3.0
    elif total < 1_000:
        hidden, alpha_scale = (256, 128, 64), 1.5
    elif total < 3_000:
        hidden, alpha_scale = (512, 256, 128, 64), 1.0
    else:
        hidden, alpha_scale = (512, 256, 128, 64), 0.75

    if n_features <= 32 and total < 3_000:
        hidden = tuple(max(32, h // 2) for h in hidden)

    alpha = float(base["alpha"] * alpha_scale)
    return dict(base, hidden_layer_sizes=hidden, alpha=alpha)


def available() -> bool:
    return MLPClassifier is not None


def run_c2st(X_a: np.ndarray, X_b: np.ndarray, arch: dict, seed: int = 0,
            n_splits: int = 5,
            progress_cb: Callable[[int, int], None] | None = None) -> dict:
    """Binary C2ST between two feature sets — thin wrapper around
    :func:`run_c2st_multi` with two groups (kept for call sites that only
    ever compare a pair, e.g. real-vs-one-model fidelity)."""
    return run_c2st_multi({"a": X_a, "b": X_b}, arch, seed, n_splits, progress_cb)


def run_c2st_multi(groups: dict[str, np.ndarray], arch: dict, seed: int = 0,
                   n_splits: int = 5,
                   progress_cb: Callable[[int, int], None] | None = None) -> dict:
    """Stratified k-fold MLP classifier-two-sample-test across >=2 groups.

    Generalizes the classic binary C2ST to N groups (e.g. IBD vs T2D vs CRC vs
    healthy all at once, rather than one pairwise comparison at a time): every
    group is balanced to the smallest group's size (mirroring the
    logistic-regression C2ST helpers in ``experiments/evaluate_suite.py`` /
    ``experiments/disease_baseline_c2st.py``, which balance pairs the same
    way), then a single multi-class MLP is trained per fold and scored on the
    held-out fold. With exactly 2 groups this reduces to the ordinary binary
    C2ST (ROC curve included); with >2 it reports macro one-vs-rest AUC, a
    per-class one-vs-rest AUC breakdown, and an out-of-fold confusion matrix.

    ``groups`` maps a group label to its feature matrix (e.g. CLR
    proportions already sliced to that group's rows). ``progress_cb``, if
    given, is called ``progress_cb(folds_done, n_splits)`` after each fold —
    wire it to a Streamlit progress bar so a run of more than a couple of
    folds isn't a silent multi-second wait.
    """
    if MLPClassifier is None:
        raise RuntimeError("scikit-learn is required for C2ST (pip install scikit-learn)")
    names = list(groups)
    if len(names) < 2:
        raise ValueError("need >=2 groups")
    sizes = {g: len(groups[g]) for g in names}
    short = [g for g, n in sizes.items() if n < 10]
    if short:
        raise ValueError(f"need >=10 samples per group (short: {', '.join(short)})")
    K = len(names)
    n = min(sizes.values())
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [], []
    for i, g in enumerate(names):
        idx = rng.choice(sizes[g], n, replace=False)
        X_parts.append(np.asarray(groups[g])[idx])
        y_parts.append(np.full(n, i, dtype=int))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)

    n_splits = max(2, min(int(n_splits), n))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_auc, fold_acc = [], []
    oof_pred = np.full((len(y), K), np.nan)
    for i, (tr, te) in enumerate(skf.split(X, y)):
        clf = MLPClassifier(random_state=seed, **arch)
        clf.fit(X[tr], y[tr])
        proba = clf.predict_proba(X[te])
        # predict_proba's columns follow clf.classes_, which can omit a class
        # entirely absent from this fold's training split — realign to a
        # stable K-wide layout so oof_pred can be pooled across folds.
        full = np.zeros((len(te), K))
        full[:, clf.classes_] = proba
        oof_pred[te] = full
        fold_acc.append(float(accuracy_score(y[te], full.argmax(1))))
        if K == 2:
            fold_auc.append(float(roc_auc_score(y[te], full[:, 1])))
        else:
            try:
                fold_auc.append(float(roc_auc_score(
                    y[te], full, multi_class="ovr", average="macro")))
            except ValueError:                                # a fold missed a class
                fold_auc.append(float("nan"))
        if progress_cb is not None:
            progress_cb(i + 1, n_splits)

    y_pred_oof = oof_pred.argmax(1)
    result = dict(
        classes=names,
        auc_mean=float(np.nanmean(fold_auc)), auc_std=float(np.nanstd(fold_auc)),
        acc_mean=float(np.mean(fold_acc)), acc_std=float(np.std(fold_acc)),
        fold_auc=fold_auc, fold_acc=fold_acc, n_per_group=n,
        confusion=confusion_matrix(y, y_pred_oof, labels=list(range(K))),
    )
    if K == 2:
        fpr, tpr, _ = roc_curve(y, oof_pred[:, 1])
        result["fpr"], result["tpr"] = fpr, tpr
        result["overall_auc"] = float(roc_auc_score(y, oof_pred[:, 1]))
    else:
        result["overall_auc"] = float(roc_auc_score(
            y, oof_pred, multi_class="ovr", average="macro"))
        per_class = {}
        for i, g in enumerate(names):
            try:
                per_class[g] = float(roc_auc_score((y == i).astype(int), oof_pred[:, i]))
            except ValueError:
                per_class[g] = float("nan")
        result["per_class_auc"] = per_class
    return result


def run_c2st_pairwise(groups: dict[str, np.ndarray], arch: dict, seed: int = 0,
                      n_splits: int = 5,
                      progress_cb: Callable[[int, int], None] | None = None) -> dict:
    """Pairwise binary C2ST across >=2 groups — the C2ST analog of
    ``lib.mmd.mmd2_pairwise``. Every unordered pair of groups gets its OWN binary
    C2ST (rather than one joint multi-class classifier), returning a symmetric AUC
    matrix (+ std). Lets you compare many batches/choices at once and read off which
    are distinguishable from which: AUC~0.5 = indistinguishable, ~1.0 = separable.
    ``progress_cb(pairs_done, n_pairs)`` drives a Streamlit progress bar."""
    names = list(groups)
    if len(names) < 2:
        raise ValueError("need >=2 groups")
    K = len(names)
    A = np.full((K, K), np.nan)
    S = np.full((K, K), np.nan)
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    for done, (i, j) in enumerate(pairs):
        res = run_c2st_multi({names[i]: groups[names[i]], names[j]: groups[names[j]]},
                             arch, seed, n_splits)
        A[i, j] = A[j, i] = res["auc_mean"]
        S[i, j] = S[j, i] = res["auc_std"]
        if progress_cb is not None:
            progress_cb(done + 1, len(pairs))
    return dict(names=names, auc=A, auc_std=S)

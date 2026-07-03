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


# Default architectures tuned to each cohort's taxon count K and sample size:
# cMD (K=130 species, ~18.8k samples) can support a slightly wider/deeper net
# than HMC (K~61 genera, noisier 16S counts) without overfitting a two-class
# split. Both are small enough to fit in a few seconds per CV fold.
DEFAULT_ARCH = {
    "cmd": dict(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
                learning_rate_init=1e-3, max_iter=300, early_stopping=True),
    "hmc": dict(hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-3,
                learning_rate_init=1e-3, max_iter=300, early_stopping=True),
}


def default_arch(source: str) -> dict:
    return dict(DEFAULT_ARCH.get(source, DEFAULT_ARCH["cmd"]))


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

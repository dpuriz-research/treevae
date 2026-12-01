#!/usr/bin/env python
"""Leave-one-study-out disease prediction from raw composition, u, and z.

The checkpoint's own config rebuilds one row-aligned bundle of metadata,
compositions, counts, and study codes. Posterior-mean u and z are encoded from
those counts in the same order; an older z_latents.parquet is never joined by
position. Disease labels are used only by the downstream logistic regressions.

This is a *transductive representation* experiment: the VAE checkpoint was
fitted using unlabeled samples from all studies, including each held-out study.
Only the disease classifier is trained leave-one-study-out. In particular, the
study-conditioned encoder and u-to-z map cannot encode a genuinely new study
ID without an additional model design.

Usage (from the repository root, including on DSI):
    REQUIRE='torch, pandas, sklearn, matplotlib' ./experiments/py.sh \
      experiments/evaluate_disease_loso.py \
      --run outputs/sec331_100k/disease_nonnewborn/disease_nonnewborn_dtm_uzmhattn

Outputs to <run>/disease_loso/ unless --out-dir is supplied:
    study_counts.csv       All studies' case/control counts and eligibility
    per_study_auroc.csv    Observed and permutation-null AUROC per study/space
    paired_differences.csv  Paired u-vs-raw and u-vs-z study effects
    summary.csv            Equal-study macro AUROCs and paired differences
    auroc_by_study.png     Per-study comparison (unless --no-plot)
    provenance.json        Checkpoint, cohort, features, and classifier contract
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from treevae.loader import build_model, load_bundle  # noqa: E402


PROTOCOLS = (
    ("CRC_primary_20", "CRC", 20, "primary"),
    ("IBD_exploratory_10", "IBD", 10, "exploratory"),
    ("IBD_exploratory_20", "IBD", 20, "exploratory"),
)
TARGET_TOKENS = frozenset({"IBD", "CRC", "T2D"})
SPACES = ("raw_clr", "u", "z")


def repo_path(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_strings(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def clr(proportions: np.ndarray, pseudocount: float) -> np.ndarray:
    """Fixed, per-row CLR transform; no information is fitted on held-out rows."""
    values = np.log(np.asarray(proportions, dtype=np.float64) + pseudocount)
    return values - values.mean(axis=1, keepdims=True)


def disease_masks(disease_raw: pd.Series, target: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Token-matched cases, exact-healthy controls, and overlapping cases.

    Comorbidities other than IBD/CRC/T2D remain valid target cases; e.g.
    IBD;perianal_fistula is IBD. CRC;T2D is excluded from both CRC classes.
    """
    labels = disease_raw.fillna("").astype(str).to_numpy()
    tokens = [set(part.strip() for part in label.split(";") if part.strip())
              for label in labels]
    has_target = np.fromiter((target in row for row in tokens), dtype=bool,
                             count=len(tokens))
    overlap = np.fromiter((bool((row & TARGET_TOKENS) - {target}) for row in tokens),
                          dtype=bool, count=len(tokens)) & has_target
    cases = has_target & ~overlap
    healthy = labels == "healthy"
    if np.any(cases & healthy):
        raise AssertionError("case/control labels overlap")
    return cases, healthy, overlap


def study_cell_weights(study: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Equal total weight for every training study x disease class cell."""
    weights = np.zeros(len(labels), dtype=np.float64)
    for batch in np.unique(study):
        for cls in (0, 1):
            cell = (study == batch) & (labels == cls)
            n = int(cell.sum())
            if n == 0:
                raise ValueError(f"training study {batch!r} lacks class {cls}")
            weights[cell] = 1.0 / n
    weights *= len(labels) / weights.sum()  # keep C comparable across folds
    return weights


def score_fold(features: np.ndarray, labels: np.ndarray, studies: np.ndarray,
               train_idx: np.ndarray, test_idx: np.ndarray, C: float,
               train_labels: np.ndarray | None = None) -> float:
    """Fit only on training rows; optionally permute their labels for a null."""
    y_train = (labels if train_labels is None else train_labels)[train_idx]
    y_test = labels[test_idx]  # always score against true held-out labels
    if len(np.unique(y_train)) != 2 or len(np.unique(y_test)) != 2:
        raise ValueError("AUROC requires both cases and controls in train and test")
    classifier = Pipeline([
        ("scale", StandardScaler()),
        ("logit", LogisticRegression(C=C, max_iter=3000, solver="lbfgs")),
    ])
    weights = study_cell_weights(studies[train_idx], y_train)
    classifier.fit(features[train_idx], y_train, logit__sample_weight=weights)
    scores = classifier.decision_function(features[test_idx])
    return float(roc_auc_score(y_test, scores))


def permute_within_study(labels: np.ndarray, studies: np.ndarray,
                         eligible_rows: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """One seeded null assignment, preserving each study's class counts."""
    permuted = labels.copy()
    for study in np.unique(studies[eligible_rows]):
        idx = np.flatnonzero(eligible_rows & (studies == study))
        permuted[idx] = rng.permutation(labels[idx])
    return permuted


def extract_features(model, bundle: dict, device: torch.device,
                     batch_size: int, pseudocount: float) -> dict[str, np.ndarray]:
    """Encode u and z from the very same rows used for the raw CLR baseline."""
    counts = bundle["dataset"].counts
    batches = bundle["b_n"]
    proportions = bundle["dataset"].props.numpy()
    n = len(counts)
    if not (len(batches) == len(proportions) == n):
        raise ValueError("counts/proportions/batch length mismatch")
    if not all(hasattr(model, name) for name in
               ("_enc_hidden", "_posterior_mean", "_apply_uz")):
        raise TypeError("checkpoint model does not expose posterior u/z encoding")

    us, zs = [], []
    model.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            x = counts[start:stop].to(device)
            b = batches[start:stop].to(device)
            hidden = model._enc_hidden(x, b)
            u = model._posterior_mean(hidden)
            z = model._apply_uz(u, b, h=hidden, posterior=True)
            us.append(u.detach().cpu().numpy())
            zs.append(z.detach().cpu().numpy())
    matrices = {
        "raw_clr": clr(proportions, pseudocount),
        "u": np.concatenate(us),
        "z": np.concatenate(zs),
    }
    for name, matrix in matrices.items():
        if matrix.shape[0] != n or not np.isfinite(matrix).all():
            raise ValueError(f"{name} has missing, nonfinite, or misaligned rows")
    return matrices


def evaluate(features: dict[str, np.ndarray], metadata: pd.DataFrame,
             C: float, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return study counts, long AUROCs, paired effects, and macro summary."""
    studies = metadata["study_name"].astype(str).to_numpy()
    all_studies = sorted(pd.unique(studies))
    count_rows, auc_rows, paired_rows, summary_rows = [], [], [], []
    rng = np.random.default_rng(seed)

    for disease in ("CRC", "IBD"):
        cases, healthy, overlap = disease_masks(metadata["disease"], disease)
        per_study = {}
        for study in all_studies:
            in_study = studies == study
            n_case, n_control = int((cases & in_study).sum()), int((healthy & in_study).sum())
            per_study[study] = (n_case, n_control)
            count_rows.append({
                "disease": disease, "study": study,
                "n_case_token": int(((cases | overlap) & in_study).sum()),
                "n_case_excluded_overlap": int((overlap & in_study).sum()),
                "n_case": n_case, "n_healthy_control": n_control,
                "eligible_10": n_case >= 10 and n_control >= 10,
                "eligible_20": n_case >= 20 and n_control >= 20,
            })

        for protocol, target, minimum, analysis in PROTOCOLS:
            if target != disease:
                continue
            eligible = [study for study in all_studies
                        if min(per_study[study]) >= minimum]
            if len(eligible) < 2:
                raise ValueError(f"{protocol}: fewer than two eligible studies")
            eligible_rows = (cases | healthy) & np.isin(studies, eligible)
            y = cases.astype(np.int8)
            y_null = permute_within_study(y, studies, eligible_rows, rng)
            fold_rows = []
            for held_out in eligible:
                test_idx = np.flatnonzero(eligible_rows & (studies == held_out))
                train_idx = np.flatnonzero(eligible_rows & (studies != held_out))
                n_case, n_control = per_study[held_out]
                row = {
                    "protocol": protocol, "analysis": analysis,
                    "disease": disease, "min_per_class": minimum,
                    "held_out_study": held_out,
                    "n_held_out_case": n_case,
                    "n_held_out_healthy": n_control,
                    "n_train_case": int(y[train_idx].sum()),
                    "n_train_healthy": int(len(train_idx) - y[train_idx].sum()),
                    "n_train_studies": len(eligible) - 1,
                }
                for space in SPACES:
                    auc = score_fold(features[space], y, studies,
                                     train_idx, test_idx, C)
                    null_auc = score_fold(features[space], y, studies,
                                          train_idx, test_idx, C,
                                          train_labels=y_null)
                    auc_rows.append(dict(row, space=space, auroc=auc,
                                         null_auroc=null_auc))
                    row[f"auroc_{space}"] = auc
                    row[f"null_auroc_{space}"] = null_auc
                row["u_minus_raw_clr"] = row["auroc_u"] - row["auroc_raw_clr"]
                row["u_minus_z"] = row["auroc_u"] - row["auroc_z"]
                row["z_minus_raw_clr"] = row["auroc_z"] - row["auroc_raw_clr"]
                fold_rows.append(row)
                paired_rows.append(row)

            fold = pd.DataFrame(fold_rows)
            summary = {
                "protocol": protocol, "analysis": analysis,
                "disease": disease, "min_per_class": minimum,
                "n_studies": len(fold),
                "n_cases": int(fold["n_held_out_case"].sum()),
                "n_healthy_controls": int(fold["n_held_out_healthy"].sum()),
            }
            for key in ("auroc_raw_clr", "auroc_u", "auroc_z",
                        "u_minus_raw_clr", "u_minus_z", "z_minus_raw_clr",
                        "null_auroc_raw_clr", "null_auroc_u", "null_auroc_z"):
                summary[f"macro_{key}"] = float(fold[key].mean())
                summary[f"median_{key}"] = float(fold[key].median())
                summary[f"sd_{key}"] = float(fold[key].std(ddof=1))
            summary_rows.append(summary)

    return (pd.DataFrame(count_rows), pd.DataFrame(auc_rows),
            pd.DataFrame(paired_rows), pd.DataFrame(summary_rows))


def plot_results(paired: pd.DataFrame, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (("CRC_primary_20", "CRC, ≥20 per class"),
              ("IBD_exploratory_10", "IBD, ≥10 per class"))
    colors = {"raw_clr": "#727B88", "u": "#2B668C", "z": "#D68545"}
    labels = {"raw_clr": "Raw CLR", "u": "u", "z": "z"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True,
                             gridspec_kw={"width_ratios": [1.45, 1]})
    for ax, (protocol, title) in zip(axes, panels):
        rows = paired.loc[paired["protocol"] == protocol].sort_values("held_out_study")
        ys = np.arange(len(rows))
        for i, space in enumerate(SPACES):
            offset = (i - 1) * 0.23
            ax.scatter(rows[f"auroc_{space}"], ys + offset, s=40,
                       color=colors[space], label=labels[space], zorder=3)
        ax.axvline(0.5, color="#999999", lw=1, ls="--")
        ax.set_yticks(ys)
        ax.set_yticklabels(rows["held_out_study"].tolist(), fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.set_xlabel("Held-out study AUROC")
        ax.grid(axis="x", alpha=0.2)
        ax.invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Cross-study disease prediction on frozen representations", fontsize=12)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True,
                        help="run directory containing best_model.pt")
    parser.add_argument("--out-dir", default=None,
                        help="output directory (default <run>/disease_loso)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="posterior encoding batch size")
    parser.add_argument("--C", type=float, default=1.0,
                        help="fixed logistic regression inverse regularization")
    parser.add_argument("--pseudocount", type=float, default=1e-6,
                        help="fixed pseudocount for raw CLR")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for the within-study training-label permutation")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.C <= 0 or args.pseudocount <= 0:
        parser.error("--batch-size, --C, and --pseudocount must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    run = repo_path(args.run)
    checkpoint_path = run / "best_model.pt"
    if not checkpoint_path.is_file():
        parser.error(f"checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config.get("loader", "cmd") != "cmd":
        parser.error("this disease experiment requires a cMD checkpoint")
    data_path = ROOT / config["data_dir"] / "relative_abundance.parquet"
    if not data_path.is_file():
        parser.error(f"cMD abundance table unavailable: {data_path}; run where "
                     "the checkpoint's source data are materialized")

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    print(f"Loading checkpoint and aligned cohort: {checkpoint_path}", flush=True)
    bundle = load_bundle(config, ROOT)
    metadata = bundle["metadata"]
    if "disease" not in metadata or "study_name" not in metadata:
        raise ValueError("bundle metadata requires disease and study_name")
    if not metadata.index.is_unique:
        raise ValueError("sample IDs are not unique")
    if not (len(metadata) == len(bundle["dataset"]) == len(bundle["b_n"])):
        raise ValueError("metadata/dataset/batch rows are not aligned")
    if not np.array_equal(metadata["batch_idx"].to_numpy(), bundle["b_n"].numpy()):
        raise ValueError("metadata and dataset study codes are not aligned")
    if (checkpoint.get("K") != bundle["K"] or
            checkpoint.get("n_batches") != bundle["n_batches"] or
            checkpoint.get("taxa") != bundle["taxa"]):
        raise ValueError("checkpoint taxa/batch dimensions differ from rebuilt cohort")

    model = build_model(checkpoint, bundle, device=device)
    print(f"Encoding {len(metadata):,} samples on {device}...", flush=True)
    features = extract_features(model, bundle, device, args.batch_size,
                                args.pseudocount)
    counts, aurocs, paired, summary = evaluate(features, metadata, args.C,
                                              seed=args.seed)
    out = repo_path(args.out_dir) if args.out_dir else run / "disease_loso"
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out / "study_counts.csv", index=False)
    aurocs.to_csv(out / "per_study_auroc.csv", index=False)
    paired.to_csv(out / "paired_differences.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    if not args.no_plot:
        plot_results(paired, out / "auroc_by_study.png")

    provenance = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "cohort_source": str(data_path),
        "n_samples": len(metadata),
        "n_studies": int(metadata["study_name"].nunique()),
        "n_taxa": bundle["K"],
        "sample_id_order_sha256": sha256_strings(metadata.index),
        "taxa_order_sha256": sha256_strings(bundle["taxa"]),
        "model_type": checkpoint.get("model_type"),
        "batch_col": config.get("batch_col", "study_name"),
        "label_col": config.get("label_col"),
        "feature_dimensions": {name: matrix.shape[1] for name, matrix in features.items()},
        "protocols": [{"name": name, "disease": disease,
                       "minimum_cases_and_healthy_per_study": minimum,
                       "analysis": analysis}
                      for name, disease, minimum, analysis in PROTOCOLS],
        "case_definition": "target disease is a semicolon-delimited token; exclude rows also tagged with another of IBD, CRC, or T2D",
        "control_definition": "disease exactly equals healthy",
        "raw_features": f"CLR(proportions + {args.pseudocount:g})",
        "latent_features": "posterior means from checkpoint, counts and batch IDs in rebuilt bundle order",
        "classifier": {"model": "LogisticRegression", "C": args.C,
                       "max_iter": 3000, "solver": "lbfgs",
                       "scaler": "StandardScaler fitted on training studies only",
                       "training_weight": "equal total weight per study x class cell",
                       "tuning": "C fixed before evaluation; no held-out study tuning"},
        "negative_control": {"kind": "one seeded within-study permutation of training labels",
                             "seed": args.seed,
                             "preserves": "case/control counts in each study",
                             "test_labels": "true labels of held-out study",
                             "purpose": "diagnostic only; one permutation is not a significance test"},
        "validation_scope": "LOSO disease classifier on a frozen VAE fitted without disease labels but with unlabeled samples from all studies",
        "device": str(device),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(summary.to_string(index=False), flush=True)
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare prespecified disease-associated taxa with within-study contrasts.

The literature panel is fixed below, before inspecting this run's case/control
effects. A marker absent from the fitted feature set is reported as unavailable,
not scored as a disagreement. This is literature concordance, not independent
replication: some public cohorts overlap the cited meta-analyses.

For each eligible study and marker the effect is

    mean(CLR abundance | disease) - mean(CLR abundance | healthy),

where CLR uses all fitted taxa and the same relative-abundance pseudocount in
both spaces. The raw comparison uses the cohort's observed compositions. For a
TreeDMVAE checkpoint, the corrected comparison decodes q(u|x,s) with the u→z
study residual omitted. It uses the mean of each decoder Beta split, without
applying a study-specific zero-inflation gate. This is a direct model-implied
composition, not a second batch-correction fit. Posterior draws vary u only;
their intervals do not include participant-sampling or study uncertainty.

Example:
    ./experiments/py.sh experiments/evaluate_literature_taxa.py \
      --run-dir outputs/sec331_100k/disease_nonnewborn/disease_nonnewborn_dtm_uzmhattn \
      --root . --out-dir outputs/validation/literature_taxa \
      --disease both --min-per-arm 10 --draws 32 --device cpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from treevae.dm import TreeDMVAE  # noqa: E402
from treevae.loader import build_model, load_bundle  # noqa: E402
from treevae.tree import tree_ratio_to_proportions  # noqa: E402


@dataclass(frozen=True)
class Marker:
    disease: str
    taxon: str
    expected_sign: int  # +1 means enriched in cases; -1 means depleted
    source: str
    source_scope: str


# Primary cross-cohort analyses, with direction stated by the source.
# Ning et al., Nat Commun 2023, Results "Cross-cohort integrative analysis".
IBD_SOURCE = "https://www.nature.com/articles/s41467-023-42788-0"
# Yu et al., Gut 2017, Results "Taxonomic alterations in CRC gut microbiomes".
# All three were enriched in CRC versus controls; the paper tested them in
# further cohorts. Some of those cohorts also appear in curatedMetagenomicData.
CRC_SOURCE = "https://doi.org/10.1136/gutjnl-2015-309800"
TARGET_TOKENS = frozenset({"IBD", "CRC", "T2D"})

MARKERS = (
    Marker("IBD", "Faecalibacterium prausnitzii", -1, IBD_SOURCE,
           "IBD versus controls, species-level meta-analysis"),
    Marker("IBD", "Roseburia intestinalis", -1, IBD_SOURCE,
           "IBD versus controls, species-level meta-analysis"),
    Marker("IBD", "Escherichia coli", +1, IBD_SOURCE,
           "IBD versus controls, species-level meta-analysis"),
    Marker("CRC", "Parvimonas micra", +1, CRC_SOURCE,
           "CRC versus controls; enriched by three taxonomic methods"),
    Marker("CRC", "Peptostreptococcus stomatis", +1, CRC_SOURCE,
           "CRC versus controls; enriched by two taxonomic methods"),
    Marker("CRC", "Fusobacterium nucleatum", +1, CRC_SOURCE,
           "CRC versus controls; enriched by three taxonomic methods"),
)

AVAILABILITY_COLUMNS = [
    "disease", "taxon", "expected_direction", "source", "source_scope",
    "available", "fitted_taxon", "fitted_taxon_index", "reason",
]
STUDY_COLUMNS = [
    "disease", "study", "n_case_token", "n_case_excluded_overlap",
    "n_case", "n_control", "eligible",
]
EFFECT_COLUMNS = [
    "disease", "taxon", "source", "expected_direction", "study", "space",
    "draw", "effect_clr_case_minus_healthy", "agrees_with_literature",
    "n_case", "n_control",
]
DRAW_COLUMNS = [
    "disease", "taxon", "source", "expected_direction", "space", "draw",
    "n_studies", "n_agree", "fraction_agree", "mean_study_effect_clr",
    "median_study_effect_clr",
]
SUMMARY_COLUMNS = [
    "disease", "taxon", "source", "expected_direction", "space", "status",
    "n_studies", "n_draws", "n_agree_median", "fraction_agree_median",
    "fraction_agree_q05", "fraction_agree_q95",
    "mean_study_effect_clr_median", "mean_study_effect_clr_q05",
    "mean_study_effect_clr_q95",
]


def _taxon_key(name: str) -> str:
    return str(name).removeprefix("species:").strip().casefold()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_strings(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def marker_availability(taxa: list[str], markers: tuple[Marker, ...]) -> pd.DataFrame:
    lookup: dict[str, tuple[int, str]] = {}
    for index, taxon in enumerate(taxa):
        key = _taxon_key(taxon)
        if key in lookup:
            raise ValueError(f"Ambiguous fitted taxon name after normalization: {taxon}")
        lookup[key] = (index, str(taxon))
    rows = []
    for marker in markers:
        found = lookup.get(_taxon_key(marker.taxon))
        rows.append({
            "disease": marker.disease,
            "taxon": marker.taxon,
            "expected_direction": "enriched" if marker.expected_sign > 0 else "depleted",
            "source": marker.source,
            "source_scope": marker.source_scope,
            "available": found is not None,
            "fitted_taxon": found[1] if found else "",
            "fitted_taxon_index": found[0] if found else np.nan,
            "reason": "" if found else "not in fitted species set after cohort/tree/prevalence filters",
        })
    return pd.DataFrame(rows, columns=AVAILABILITY_COLUMNS)


def _clr(props: np.ndarray, pseudocount: float) -> np.ndarray:
    if props.ndim != 2 or not np.isfinite(props).all() or (props < 0).any():
        raise ValueError("Compositions must be finite, nonnegative 2D arrays")
    logged = np.log(props.astype(np.float64) + pseudocount)
    return logged - logged.mean(axis=1, keepdims=True)


def _study_names(metadata: pd.DataFrame, config: dict) -> np.ndarray:
    col = config.get("batch_col", "study_name")
    if col not in metadata:
        col = "batch_label"
    if col not in metadata:
        raise ValueError("Metadata has neither configured batch column nor batch_label")
    return metadata[col].fillna("<missing study>").astype(str).to_numpy()


def _disease_masks(disease_raw: pd.Series, target: str):
    """Mirror evaluate_disease_loso.py's semicolon-token case definition."""
    labels = disease_raw.fillna("").astype(str).str.strip().to_numpy()
    tokens = [set(part.strip() for part in label.split(";") if part.strip())
              for label in labels]
    has_target = np.fromiter((target in row for row in tokens), dtype=bool,
                             count=len(tokens))
    overlap = np.fromiter((bool((row & TARGET_TOKENS) - {target}) for row in tokens),
                          dtype=bool, count=len(tokens)) & has_target
    cases = has_target & ~overlap
    healthy = labels == "healthy"
    return cases, healthy, overlap


def _eligible_groups(metadata: pd.DataFrame, config: dict, diseases: tuple[str, ...],
                     min_per_arm: int):
    """Use LOSO-compatible case tokens and exact healthy controls."""
    studies = _study_names(metadata, config)
    counts_rows = []
    groups_global = {}
    for disease in diseases:
        cases, healthy, overlap = _disease_masks(metadata["disease"], disease)
        for study in sorted(set(studies)):
            in_study = studies == study
            case = np.flatnonzero(in_study & cases)
            control = np.flatnonzero(in_study & healthy)
            eligible = len(case) >= min_per_arm and len(control) >= min_per_arm
            counts_rows.append({"disease": disease, "study": study,
                                "n_case_token": int((in_study & (cases | overlap)).sum()),
                                "n_case_excluded_overlap": int((in_study & overlap).sum()),
                                "n_case": len(case), "n_control": len(control),
                                "eligible": eligible})
            if eligible:
                groups_global[(disease, study)] = (case, control)
    counts = pd.DataFrame(counts_rows, columns=STUDY_COLUMNS)
    if not groups_global:
        return counts, np.empty(0, dtype=np.int64), {}
    selected = np.unique(np.concatenate([
        arm for pair in groups_global.values() for arm in pair
    ])).astype(np.int64)
    to_local = np.full(len(metadata), -1, dtype=np.int64)
    to_local[selected] = np.arange(len(selected))
    groups_local = {key: (to_local[case], to_local[control])
                    for key, (case, control) in groups_global.items()}
    return counts, selected, groups_local


def _effects(clr: np.ndarray, groups: dict, available: pd.DataFrame,
             space: str, draw: int) -> list[dict]:
    rows = []
    for (disease, study), (case, control) in groups.items():
        subset = available[(available.disease == disease) & available.available]
        if subset.empty:
            continue
        indices = subset.fitted_taxon_index.astype(int).to_numpy()
        delta = clr[case][:, indices].mean(axis=0) - clr[control][:, indices].mean(axis=0)
        for marker, effect in zip(subset.itertuples(index=False), delta):
            expected = +1 if marker.expected_direction == "enriched" else -1
            rows.append({
                "disease": disease, "taxon": marker.taxon, "source": marker.source,
                "expected_direction": marker.expected_direction, "study": study,
                "space": space, "draw": draw,
                "effect_clr_case_minus_healthy": float(effect),
                "agrees_with_literature": bool(np.sign(effect) == expected),
                "n_case": len(case), "n_control": len(control),
            })
    return rows


@torch.no_grad()
def _decode_tree_dm_posterior(model: TreeDMVAE, counts: torch.Tensor,
                              studies: torch.Tensor, n_draws: int,
                              chunk_size: int, seed: int):
    """Yield (space, draw, compositions) from q(u|x,s) and the DTM mean head.

    Each output is complete and row-aligned with counts. This handles diagonal,
    low-rank, full, and Dirichlet u posteriors through the model's own sampler.
    DTM's (a,b) head is a function of u alone; the ignored gate is the only
    reason decode receives the original s rather than None.
    """
    chunks = []
    device = next(model.parameters()).device
    for start in range(0, len(counts), chunk_size):
        stop = min(start + chunk_size, len(counts))
        c = counts[start:stop].to(device)
        s = studies[start:stop].to(device)
        h = model._enc_hidden(c, s)
        mu, logvar, factor = model._posterior(h)
        chunks.append((mu, logvar, factor, s))

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    for draw in [-1, *range(n_draws)]:
        pieces = []
        for mu, logvar, factor, s in chunks:
            u = mu if draw == -1 else model._reparam_q(mu, logvar, factor)
            a, b, _gate_logits = model.decode(u, s)
            theta = (a / (a + b)).clamp(1e-6, 1 - 1e-6)
            props = tree_ratio_to_proportions(torch.logit(theta),
                                               model.left_mask, model.parent_mask)
            pieces.append(props.cpu().numpy())
        out = np.concatenate(pieces, axis=0)
        if not np.isfinite(out).all() or not np.allclose(out.sum(1), 1, atol=1e-4):
            raise ValueError("Decoded DTM compositions are nonfinite or do not sum to one")
        yield ("decoded_u_mean" if draw == -1 else "decoded_u_posterior"), draw, out


def _summaries(effects: pd.DataFrame, available: pd.DataFrame,
               study_counts: pd.DataFrame, decoded_status: str):
    draw_rows = []
    for (disease, taxon, source, direction, space, draw), part in effects.groupby(
            ["disease", "taxon", "source", "expected_direction", "space", "draw"],
            sort=True):
        agree = part.agrees_with_literature.to_numpy(dtype=bool)
        delta = part.effect_clr_case_minus_healthy.to_numpy(dtype=float)
        draw_rows.append({
            "disease": disease, "taxon": taxon, "source": source,
            "expected_direction": direction, "space": space, "draw": int(draw),
            "n_studies": len(part), "n_agree": int(agree.sum()),
            "fraction_agree": float(agree.mean()),
            "mean_study_effect_clr": float(delta.mean()),
            "median_study_effect_clr": float(np.median(delta)),
        })
    draw_summary = pd.DataFrame(draw_rows, columns=DRAW_COLUMNS)

    summary_rows = []
    for marker in available.itertuples(index=False):
        n_studies = int(study_counts.loc[
            (study_counts.disease == marker.disease) & study_counts.eligible,
            "study"].nunique())
        for space in ("raw", "decoded_u_mean", "decoded_u_posterior"):
            subset = draw_summary[(draw_summary.disease == marker.disease)
                                  & (draw_summary.taxon == marker.taxon)
                                  & (draw_summary.space == space)]
            if not marker.available:
                status = "unavailable_taxon"
            elif n_studies == 0:
                status = "no_eligible_studies"
            elif space != "raw" and decoded_status != "available":
                status = decoded_status
            elif subset.empty:
                status = "no_draws"
            else:
                status = "scored"
            fractions = subset.fraction_agree.to_numpy(dtype=float)
            means = subset.mean_study_effect_clr.to_numpy(dtype=float)
            agrees = subset.n_agree.to_numpy(dtype=float)
            def q(values, probability):
                return float(np.quantile(values, probability)) if len(values) else np.nan
            summary_rows.append({
                "disease": marker.disease, "taxon": marker.taxon,
                "source": marker.source,
                "expected_direction": marker.expected_direction, "space": space,
                "status": status, "n_studies": n_studies,
                "n_draws": len(subset), "n_agree_median": q(agrees, .5),
                "fraction_agree_median": q(fractions, .5),
                "fraction_agree_q05": q(fractions, .05),
                "fraction_agree_q95": q(fractions, .95),
                "mean_study_effect_clr_median": q(means, .5),
                "mean_study_effect_clr_q05": q(means, .05),
                "mean_study_effect_clr_q95": q(means, .95),
            })
    marker_summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    return draw_summary, marker_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path,
                        help="Fitted run directory containing best_model.pt")
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="Repository/data root (default: script's parent repository)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory (default: RUN_DIR/literature_taxa)")
    parser.add_argument("--disease", choices=("IBD", "CRC", "both"), default="both")
    parser.add_argument("--min-per-arm", type=int, default=10)
    parser.add_argument("--draws", type=int, default=32,
                        help="Number of q(u|x,s) draws, in addition to the posterior mean")
    parser.add_argument("--pseudocount", type=float, default=1e-6,
                        help="Relative abundance pseudocount for both CLR spaces")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.min_per_arm < 1 or args.draws < 0 or args.chunk_size < 1:
        parser.error("min-per-arm and chunk-size must be positive; draws must be nonnegative")
    if not 0 < args.pseudocount < 1:
        parser.error("pseudocount must be in (0,1)")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    root = args.root.resolve()
    run_dir = args.run_dir.resolve()
    out_dir = (args.out_dir or run_dir / "literature_taxa").resolve()
    checkpoint_path = run_dir / "best_model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config.get("loader", "cmd") != "cmd":
        raise ValueError("Literature panel is species-level cMD; this run is not cMD")
    abundance_path = root / config["data_dir"] / "relative_abundance.parquet"
    if not abundance_path.is_file():
        raise FileNotFoundError(
            f"cMD abundance table unavailable: {abundance_path}; run where the "
            "checkpoint's source data are materialized")
    bundle = load_bundle(config, root)
    metadata = bundle["metadata"]
    dataset = bundle["dataset"]
    if "disease" not in metadata or config.get("batch_col", "study_name") not in metadata:
        raise ValueError("Bundle metadata lacks disease or configured study column")
    if not metadata.index.is_unique:
        raise ValueError("Sample IDs in rebuilt metadata are not unique")
    if not (len(metadata) == len(dataset) == len(bundle["b_n"])):
        raise ValueError("Metadata, fitted dataset, and batch codes are not row-aligned")
    if ("batch_idx" not in metadata or
            not np.array_equal(metadata["batch_idx"].to_numpy(), bundle["b_n"].numpy())):
        raise ValueError("Metadata study codes differ from rebuilt dataset codes")
    if (checkpoint.get("K") != bundle["K"] or
            checkpoint.get("n_batches") != bundle["n_batches"] or
            checkpoint.get("taxa") != bundle["taxa"]):
        raise ValueError("Checkpoint taxa or batch dimensions differ from rebuilt cohort")
    selected_diseases = ("IBD", "CRC") if args.disease == "both" else (args.disease,)
    markers = tuple(m for m in MARKERS if m.disease in selected_diseases)
    availability = marker_availability(bundle["taxa"], markers)
    study_counts, selected, groups = _eligible_groups(
        metadata, config, selected_diseases, args.min_per_arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    availability.to_csv(out_dir / "marker_availability.csv", index=False)
    study_counts.to_csv(out_dir / "study_counts.csv", index=False)

    print(f"Fitted species: {len(bundle['taxa'])}; eligible case/control rows: {len(selected)}")
    for disease in selected_diseases:
        n_studies = int(study_counts.loc[
            (study_counts.disease == disease) & study_counts.eligible, "study"].nunique())
        print(f"{disease}: {n_studies} studies with >= {args.min_per_arm} target cases "
              "and healthy controls per arm")
    for marker in availability.itertuples(index=False):
        print(f"{marker.disease} {marker.taxon}: "
              f"{'available' if marker.available else 'UNAVAILABLE (not a negative result)'}")

    model = build_model(checkpoint, bundle, device=args.device)
    decoded_status = "available"
    if not isinstance(model, TreeDMVAE):
        decoded_status = "decoded_unavailable_model_family"
    elif bool(getattr(model, "zero_inflated", False)):
        decoded_status = "decoded_unavailable_study_gate"
    if decoded_status != "available":
        print(f"Decoded-u arm skipped: {decoded_status}. Raw contrasts remain available.")

    rows: list[dict] = []
    if len(selected) and bool(availability.available.any()):
        raw_props = dataset.props[selected].cpu().numpy()
        rows.extend(_effects(_clr(raw_props, args.pseudocount), groups,
                             availability, "raw", -1))
        if decoded_status == "available":
            counts = dataset.counts[selected]
            studies = bundle["b_n"][selected]
            for space, draw, props in _decode_tree_dm_posterior(
                    model, counts, studies, args.draws, args.chunk_size, args.seed):
                rows.extend(_effects(_clr(props, args.pseudocount), groups,
                                     availability, space, draw))

    effects = pd.DataFrame(rows, columns=EFFECT_COLUMNS)
    effects.to_csv(out_dir / "study_effects.csv", index=False)
    draw_summary, marker_summary = _summaries(effects, availability,
                                              study_counts, decoded_status)
    draw_summary.to_csv(out_dir / "draw_summary.csv", index=False)
    marker_summary.to_csv(out_dir / "marker_summary.csv", index=False)
    manifest = {
        "schema_version": 1,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "cohort_source": str(abundance_path),
        "sample_id_order_sha256": _sha256_strings(metadata.index),
        "taxa_order_sha256": _sha256_strings(bundle["taxa"]),
        "model_type": checkpoint.get("model_type", "tree"),
        "n_fitted_taxa": len(bundle["taxa"]),
        "n_selected_case_control_rows": int(len(selected)),
        "diseases": list(selected_diseases),
        "min_per_arm": args.min_per_arm,
        "posterior_draws": args.draws,
        "pseudocount_relative_abundance": args.pseudocount,
        "seed": args.seed,
        "decoded_status": decoded_status,
        "case_definition": (
            "target is a semicolon-delimited disease token; rows also tagged "
            "with another IBD/CRC/T2D target token are excluded"
        ),
        "control_definition": "exact disease string healthy",
        "effect_definition": "within-study mean CLR(case) minus mean CLR(healthy)",
        "aggregation": "equal-study sign agreement and equal-study mean effect",
        "decoded_definition": (
            "TreeDMVAE mean Beta splits decoded from q(u|x,s), with u-to-z "
            "study residual omitted and no study-specific gate applied"
        ),
        "uncertainty": (
            "q05/q95 over latent posterior draws only; no participant bootstrap "
            "or between-study confidence interval"
        ),
        "interpretation": (
            "Literature concordance, not independent replication; source analyses "
            "may share cohorts with this curatedMetagenomicData sample. CLR effects "
            "are unadjusted for age, sex, treatment, disease subtype, and stage."
        ),
        "markers": [asdict(marker) for marker in markers],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote literature-concordance results to {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Build and validate the local healthy age-12+ cMD batch-RE sweep.

This is the cMD counterpart of the 48-cell ``batch_re`` block in
``build_hmc_qc_zoo.py``.  Model architecture and optimization settings are held
fixed so the only cohort-level change is the established healthy age-12+ cMD
loader/filter/tree contract.

Usage::

    python experiments/build_cmd_age12plus_batchre_local.py --write --validate
    python experiments/build_cmd_age12plus_batchre_local.py --validate --check-data-tree
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "configs" / "treevae" / "cmd_age12plus_batchre_local_20260824"
EXPECTED_COUNT = 48

FAMILIES = {
    "ltn": "tree",
    "dtm": "dm_tree",
    "dm": "dm_flat",
    "ln": "flat",
}
GATES = ("nogate", "gate")
UZ_TYPES = ("linear", "xattn1", "mhattn")
CONDITIONERS = ("mlp", "uz")


@dataclass(frozen=True)
class Entry:
    index: int
    filename: str
    config: dict
    axes: dict


def _base_config() -> dict:
    return {
        "cohort": "healthy_age12plus",
        "loader": "cmd",
        "data_dir": "curatedMetagenomicData_output",
        "tree_path": "assets/metaphlan3_tree.nwk",
        "body_site": "stool",
        "min_prevalence": 0.15,
        "exclude_studies": [],
        "min_study_participants": 50,
        "one_per_subject": True,
        "subject_col": "subject_id",
        "dedup_seed": 0,
        "dedup_before_cohort_filter": False,
        "batch_presence_order": "before_prevalence",
        "batch_col": "study_name",
        "label_col": "disease",
        "row_filter_col": "age_category",
        "row_filter_vals": ["schoolage", "adult", "senior"],
        "row_filter_diseases": ["healthy"],
        "batch_presence_filters": [],
        "batch_presence_combine": "AND",
        "batch_presence_min_n": 50,
        "batch_presence_min_n_scope": "filtered",
        # This cap is a no-op for the 7,209-row cohort but records that every
        # qualifying cMD sample, rather than a top-N convenience subset, is used.
        "subsample": 10000,
        "rand_n": 0,
        "count_depth": 100000,
        "seed": 42,
        "epochs": 150,
        "lr": 0.002,
        "val_frac": 0.15,
        "patience": 60,
        "beta": 0.25,
        "beta_schedule": "linear",
        "kl_warmup": 40,
        "loss_mode": "elbo_mrvi",
        "kl_z_weight": 0.01,
        "zu_prior_scale": 0.0,
        "learn_zu_prior_scale": False,
        "sn_head_weight": 0.0,
        "latent_dim": 16,
        "hidden": 256,
        "n_layers": 4,
        # Preserve enough gradient updates on cMD's much smaller cohort.
        "batch_size": 256,
        "sample_mode": "iid",
        "enc_cond": "cov",
        "unconditional_sn": False,
        "zi_mode": "per_sample",
        "zi_gate_source": "decoder",
        "zi_objective": "legacy_presence",
        "latent_batch_re_mode": "amortized",
        "latent_batch_re_hidden": 64,
        "latent_batch_re_layers": 1,
        "latent_batch_re_embed_dim": 16,
        "latent_batch_re_init_logvar": -4.0,
    }


def _model_config(family: str) -> dict:
    cfg = {"model": FAMILIES[family]}
    if family == "ltn":
        cfg.update(
            psi_explicit_effects=True,
            psi_hetero=True,
            psi_cov="lowrank",
            psi_noise_rank=8,
            psi_cov_effect=False,
            psi_bias_empirical_init=True,
            u_prior="standard",
        )
    elif family in {"dtm", "dm"}:
        cfg.update(free_bits=0.0, gen_conc_floor=0.0)
    return cfg


def _semantic_digest(cfg: dict) -> str:
    payload = {k: v for k, v in cfg.items() if k not in {"out_dir", "_comment"}}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def build_entries() -> list[Entry]:
    entries = []
    seen = set()
    for family in FAMILIES:
        for gate in GATES:
            for uz_type in UZ_TYPES:
                for conditioner in CONDITIONERS:
                    cfg = _base_config()
                    cfg.update(_model_config(family))
                    cfg["zero_inflated"] = gate == "gate"
                    cfg["uz_type"] = uz_type
                    if uz_type in {"xattn1", "mhattn"}:
                        cfg["uz_kwargs"] = {"n_ctx": 4}
                    cfg["latent_batch_re_conditioner"] = conditioner
                    slug = f"batchre_{family}_{gate}_{uz_type}_{conditioner}_mrvi001"
                    cfg["out_dir"] = (
                        "outputs/local/cmd_age12plus_batchre_20260824/"
                        f"cmd_age12plus_{slug}"
                    )
                    cfg["_comment"] = (
                        "Local healthy age-12+ cMD counterpart of the HMC-QC "
                        "stochastic latent batch-random-effect block."
                    )
                    digest = _semantic_digest(cfg)
                    if digest in seen:
                        raise RuntimeError(f"duplicate semantic cell: {slug}")
                    seen.add(digest)
                    index = len(entries)
                    filename = f"cmd_age12plus_{index:03d}_{slug}.json"
                    axes = {
                        "task_index": index,
                        "filename": filename,
                        "family": family,
                        "model": cfg["model"],
                        "gate": gate,
                        "uz_type": uz_type,
                        "latent_batch_re_conditioner": conditioner,
                        "mrvi_weight": cfg["kl_z_weight"],
                        "out_dir": cfg["out_dir"],
                    }
                    entries.append(Entry(index, filename, cfg, axes))
    if len(entries) != EXPECTED_COUNT:
        raise RuntimeError(f"expected {EXPECTED_COUNT} cells, got {len(entries)}")
    return entries


def _validate_one(path: Path, cfg: dict) -> None:
    assert path.name.startswith("cmd_age12plus_"), path
    assert cfg.get("cohort") == "healthy_age12plus", path
    assert cfg.get("loader") == "cmd", path
    assert cfg.get("data_dir") == "curatedMetagenomicData_output", path
    assert cfg.get("tree_path") == "assets/metaphlan3_tree.nwk", path
    assert cfg.get("body_site") == "stool", path
    assert cfg.get("row_filter_col") == "age_category", path
    assert cfg.get("row_filter_vals") == ["schoolage", "adult", "senior"], path
    assert cfg.get("row_filter_diseases") == ["healthy"], path
    assert cfg.get("batch_col") == "study_name", path
    assert cfg.get("batch_presence_min_n") == 50, path
    assert cfg.get("batch_presence_min_n_scope") == "filtered", path
    assert cfg.get("min_prevalence") == 0.15, path
    assert "top_n" not in cfg, path
    assert cfg.get("rand_n") == 0, path
    assert cfg.get("subsample") == 10000, path
    assert cfg.get("model") in set(FAMILIES.values()), path
    assert cfg.get("zero_inflated") in {True, False}, path
    assert cfg.get("zi_gate_source") == "decoder", path
    assert cfg.get("zi_objective") == "legacy_presence", path
    assert cfg.get("uz_type") in UZ_TYPES, path
    if cfg["uz_type"] in {"xattn1", "mhattn"}:
        assert cfg.get("uz_kwargs", {}).get("n_ctx") == 4, path
    assert cfg.get("latent_batch_re_mode") == "amortized", path
    assert cfg.get("latent_batch_re_conditioner") in CONDITIONERS, path
    assert cfg.get("loss_mode") == "elbo_mrvi", path
    assert cfg.get("kl_z_weight") == 0.01, path
    assert cfg.get("beta") == 0.25, path
    assert cfg.get("beta_schedule") == "linear", path
    assert cfg.get("kl_warmup") == 40, path
    assert cfg.get("epochs") == 150, path
    assert cfg.get("count_depth") == 100000, path
    assert cfg.get("seed") == 42, path
    out = Path(cfg["out_dir"])
    assert out.parent.as_posix() == "outputs/local/cmd_age12plus_batchre_20260824", path


def _manifest(entries: list[Entry]) -> str:
    columns = list(entries[0].axes)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(entry.axes for entry in entries)
    return buffer.getvalue()


def _readme() -> str:
    return """# Local healthy age-12+ cMD stochastic batch-RE sweep

This is a matched 48-cell cMD counterpart of the HMC-QC random-effect block:
LTN / DTM / DM / LN x gate off/on x linear/xattn1/mhattn u-to-z mapping x
MLP/attention amortized latent batch-random-effect conditioner.

The established healthy age-12+ cMD cohort definition is used: healthy stool,
school-age/adult/senior, one sample per subject, studies with at least 50
qualifying samples, and taxa with prevalence at least 0.15. No top-N taxon
restriction is set, so all taxa passing this cohort-specific filter are used.

Run locally with:

```bash
bash experiments/run_cmd_age12plus_batchre_local.sh
```

The runner is resumable and skips any run with an existing `best_model.pt`.
"""


def write_catalog(directory: Path, entries: list[Entry]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    expected = {entry.filename for entry in entries}
    stale = {p.name for p in directory.glob("*.json")} - expected
    if stale:
        raise RuntimeError(f"refusing catalog with stale JSON files: {sorted(stale)[:5]}")
    for entry in entries:
        text = json.dumps(entry.config, indent=2, sort_keys=True) + "\n"
        path = directory / entry.filename
        if path.exists() and path.read_text() != text:
            raise RuntimeError(f"refusing to overwrite changed config: {path}")
        path.write_text(text)
    (directory / "MANIFEST.csv").write_text(_manifest(entries))
    (directory / "README.md").write_text(_readme())
    print(f"wrote/verified {len(entries)} configs in {directory}")


def validate_catalog(directory: Path, entries: list[Entry]) -> None:
    expected = {entry.filename: entry for entry in entries}
    actual = {p.name: p for p in directory.glob("*.json")}
    if set(actual) != set(expected):
        raise RuntimeError("catalog membership differs from deterministic build")
    seen_out = set()
    seen_semantics = set()
    for filename, entry in expected.items():
        path = actual[filename]
        cfg = json.loads(path.read_text())
        _validate_one(path, cfg)
        if cfg != entry.config:
            raise RuntimeError(f"config differs from deterministic build: {path}")
        if cfg["out_dir"] in seen_out:
            raise RuntimeError(f"duplicate out_dir: {cfg['out_dir']}")
        seen_out.add(cfg["out_dir"])
        digest = _semantic_digest(cfg)
        if digest in seen_semantics:
            raise RuntimeError(f"duplicate semantic config: {path}")
        seen_semantics.add(digest)
    if (directory / "MANIFEST.csv").read_text() != _manifest(entries):
        raise RuntimeError("stale manifest")
    print(f"PASS: {len(entries)} matched cMD batch-RE configs; task range 0-{len(entries)-1}")


def check_data_tree(entries: list[Entry]) -> None:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from treevae.loader import load_bundle

    bundle = load_bundle(entries[0].config, ROOT)
    k = int(bundle["K"])
    if len(bundle["taxa"]) != k or len(set(bundle["taxa"])) != k:
        raise RuntimeError("returned cMD taxa are missing or duplicated")
    if tuple(bundle["left_mask"].shape) != (k - 1, k):
        raise RuntimeError("left tree mask is not a binary K-leaf transform")
    if tuple(bundle["parent_mask"].shape) != (k - 1, k):
        raise RuntimeError("parent tree mask is not a binary K-leaf transform")
    print(
        "PASS: real-data healthy age-12+ cMD tree check — "
        f"N={len(bundle['dataset'])}, K={k}, nodes={bundle['n_nodes']}, "
        f"batches={bundle['n_batches']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--check-data-tree", action="store_true")
    args = parser.parse_args()
    entries = build_entries()
    directory = args.catalog.resolve()
    if args.write:
        write_catalog(directory, entries)
    if args.validate:
        validate_catalog(directory, entries)
    if args.check_data_tree:
        check_data_tree(entries)
    if not any((args.write, args.validate, args.check_data_tree)):
        parser.error("choose --write, --validate, or --check-data-tree")


if __name__ == "__main__":
    main()

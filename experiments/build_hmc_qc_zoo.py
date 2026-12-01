#!/usr/bin/env python
"""Build and validate the immutable, HMC-QC-only latent-model zoo.

This catalog is intentionally separate from every historical HMC directory.  It
contains only the final stool/QC cohort (``hmc_qc``), while still using the
Greengenes2 sequence-derived asset named ``assets/hmc_denovo_tree.nwk``.  The
asset is a broad superset; ``treevae.hmc.build_hmc_dataset`` selects taxa on the
final QC cohort and prunes the asset to that exact leaf set at load time.

The 188 unique cells cover:

* LTN / DTM / flat DM / flat LN;
* decoder-conditioned zero-inflation off versus on;
* linear / one-head cross-attention / multi-head attention u->z effects;
* no stochastic latent batch effect versus amortized MLP and attention versions;
* MrVI residual weights 0, .01 and .10;
* LTN and LN composition-decoder covariance parameterizations; and
* shallow, wide and larger-latent capacity controls;
* multinomial totals N=500, 5,000, 20,000 and 100,000; and
* an LTN/DTM random-seed robustness slice (7, 42 and 2026).

Every cell uses the same seeded 20,000 training rows and the recommended
``beta=.25`` linear 40-epoch warmup.  Evaluation rebuilds the full cohort.

Usage (local or after the user syncs to DSI)::

    python experiments/build_hmc_qc_zoo.py --write --validate
    python experiments/build_hmc_qc_zoo.py --validate --check-data-tree
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "configs" / "treevae" / "sweep_hmc_qc_zoo_20260824"
EXPECTED_COUNT = 188

NON_STOOL_SITE_KEYWORDS = [
    "swab", "saliva", "oral", "blood", "biops", "milk", "vagin", "skin",
    "serum", "mucos", "tissue", "aspirat", "small intestine", "rooms",
    "endothracheal", "brush", "lumen", "tumor", "scraping", "appendice",
    "esophageal", "cervicovaginal", "in vitro", "shime", "simulated",
    "incubated", "mice", "mouse",
]

FAMILIES = {
    "ltn": "tree",
    "dtm": "dm_tree",
    "dm": "dm_flat",
    "ln": "flat",
}
UZ_TYPES = ("linear", "xattn1", "mhattn")
GATES = ("nogate", "gate")
MRVI = (("mrvi000", 0.0), ("mrvi001", 0.01), ("mrvi010", 0.10))


@dataclass(frozen=True)
class Entry:
    index: int
    filename: str
    config: dict
    axes: dict


def _base_config() -> dict:
    return {
        "cohort": "hmc_qc",
        "loader": "hmc",
        "data_dir": "hmc_data",
        "sample_type": "stool",
        "sample_type_exclude": list(NON_STOOL_SITE_KEYWORDS),
        "min_depth": 5000,
        "min_richness": 10,
        "min_study_samples": 100,
        "min_prevalence": 0.15,
        # Select taxa over the exact final sample set after QC and the second
        # >=100-samples/project cut.  The all-NA lineage cannot be placed in a
        # phylogeny, so exclude it explicitly instead of silently losing it at
        # tree matching as legacy HMC runs did.
        "exact_taxa_filter": True,
        "exclude_fully_unclassified_taxa": True,
        "require_all_tree_taxa": True,
        "exclude_studies": [],
        "tree_mode": "denovo",
        "tree_path": "assets/hmc_denovo_tree.nwk",
        "batch_col": "project",
        "count_depth": 100000,
        "seed": 42,
        # Training cap only; load_bundle still defines taxa/tree on all HMC-QC
        # samples and evaluation uses the full cohort.
        "subsample": 20000,
        "epochs": 150,
        "lr": 0.002,
        "val_frac": 0.15,
        "patience": 60,
        "beta": 0.25,
        "beta_schedule": "linear",
        "kl_warmup": 40,
        "zu_prior_scale": 0.0,
        "learn_zu_prior_scale": False,
        "sn_head_weight": 0.0,
        "latent_dim": 16,
        "hidden": 256,
        "n_layers": 4,
        "batch_size": 1024,
        "sample_mode": "iid",
        "enc_cond": "cov",
        "unconditional_sn": False,
        # The coherent exact mask marginal is exponential in the number of
        # observed-zero taxa and is intentionally restricted to the small-taxa
        # playground.  At HMC-QC K=130, use the scalable legacy presence term,
        # but condition its learned logits on the decoder state for every family.
        "zi_mode": "per_sample",
        "zi_gate_source": "decoder",
        "zi_objective": "legacy_presence",
        "latent_batch_re_hidden": 64,
        "latent_batch_re_layers": 1,
        "latent_batch_re_embed_dim": 16,
        "latent_batch_re_init_logvar": -4.0,
    }


def _model_config(family: str) -> dict:
    model = FAMILIES[family]
    out = {"model": model}
    if family == "ltn":
        # Conditional stochastic LTN decoder: both mu_psi(z) and Sigma_psi(z)
        # are decoded, with no direct batch embedding in psi.
        out.update(
            psi_explicit_effects=True,
            psi_hetero=True,
            psi_cov="lowrank",
            psi_noise_rank=8,
            psi_cov_effect=False,
            psi_bias_empirical_init=True,
            u_prior="standard",
        )
    elif family in ("dtm", "dm"):
        out.update(free_bits=0.0, gen_conc_floor=0.0)
    return out


def _mrvi_config(weight: float) -> dict:
    return {
        "loss_mode": "elbo" if weight == 0 else "elbo_mrvi",
        "kl_z_weight": weight,
    }


def _uz_config(uz_type: str) -> dict:
    out = {"uz_type": uz_type}
    if uz_type in ("xattn1", "mhattn"):
        out["uz_kwargs"] = {"n_ctx": 4}
    return out


def _gate_config(gate: str) -> dict:
    return {"zero_inflated": gate == "gate"}


def _semantic_digest(config: dict) -> str:
    payload = {k: v for k, v in config.items()
               if k not in {"out_dir", "_comment"}}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def build_entries() -> list[Entry]:
    pending: list[tuple[str, dict, dict]] = []
    seen: dict[str, str] = {}

    def add(block: str, slug: str, family: str, gate: str, uz_type: str,
            mrvi_weight: float, latent_re: str = "none",
            conditioner: str = "none", decoder: str = "base",
            overrides: dict | None = None, model_override: str | None = None):
        cfg = _base_config()
        cfg.update(_model_config(family))
        if model_override is not None:
            cfg["model"] = model_override
            # These are meaningful only for the main LTN class.
            for key in ("psi_explicit_effects", "psi_hetero", "psi_cov",
                        "psi_noise_rank", "psi_cov_effect",
                        "psi_bias_empirical_init", "u_prior"):
                cfg.pop(key, None)
        cfg.update(_gate_config(gate))
        cfg.update(_uz_config(uz_type))
        cfg.update(_mrvi_config(mrvi_weight))
        cfg["latent_batch_re_mode"] = latent_re
        if latent_re == "amortized":
            cfg["latent_batch_re_conditioner"] = conditioner
        else:
            cfg["latent_batch_re_conditioner"] = "mlp"
        if overrides:
            cfg.update(copy.deepcopy(overrides))

        run_name = f"hmc_qc_zoo_20260824_{slug}"
        cfg["out_dir"] = f"outputs/gold/hmc_qc/{run_name}"
        cfg["_comment"] = (
            "HMC-QC-only zoo cell. Taxa are selected on the exact final QC "
            "cohort and the broad Greengenes2 HMC tree asset is strictly pruned "
            "to the same leaf set before model construction."
        )
        digest = _semantic_digest(cfg)
        if digest in seen:
            raise RuntimeError(f"duplicate cells: {seen[digest]} and {slug}")
        seen[digest] = slug
        axes = {
            "block": block,
            "family": family,
            "model": cfg["model"],
            "gate": gate,
            "uz_type": uz_type,
            "latent_batch_re_mode": latent_re,
            "latent_batch_re_conditioner": conditioner,
            "mrvi_weight": mrvi_weight,
            "decoder": decoder,
            "hidden": cfg["hidden"],
            "n_layers": cfg["n_layers"],
            "latent_dim": cfg["latent_dim"],
            "count_depth": cfg["count_depth"],
            "seed": cfg["seed"],
            "out_dir": cfg["out_dir"],
        }
        pending.append((slug, cfg, axes))

    # 72 core cells: matched likelihood x gate x deterministic z-effect x MrVI.
    for family in FAMILIES:
        for gate in GATES:
            for uz_type in UZ_TYPES:
                for mrvi_label, weight in MRVI:
                    slug = f"core_{family}_{gate}_{uz_type}_{mrvi_label}"
                    add("core", slug, family, gate, uz_type, weight)

    # 48 stochastic latent-batch-effect cells.  The no-RE control for each is in
    # the core block; hold MrVI=.01 while contrasting p/q conditioner families.
    for family in FAMILIES:
        for gate in GATES:
            for uz_type in UZ_TYPES:
                for conditioner in ("mlp", "uz"):
                    slug = (f"batchre_{family}_{gate}_{uz_type}_"
                            f"{conditioner}_mrvi001")
                    add("batch_re", slug, family, gate, uz_type, 0.01,
                        latent_re="amortized", conditioner=conditioner)

    # 12 non-duplicate composition-decoder covariance cells.  The conditional
    # low-rank LTN and plain LN controls (both RE states) already occur above.
    ltn_decoders = {
        "point": {
            "psi_explicit_effects": False,
            "psi_hetero": False,
            "psi_cov_effect": False,
        },
        "diag_global": {
            "psi_explicit_effects": True,
            "psi_hetero": False,
            "psi_cov": "diag",
            "psi_cov_effect": False,
        },
        "lowrank_global": {
            "psi_explicit_effects": True,
            "psi_hetero": False,
            "psi_cov": "lowrank",
            "psi_noise_rank": 8,
            "psi_cov_effect": False,
        },
    }
    ln_decoders = {
        "diag": ("ln_cov", {"psi_cov": "diag"}),
        "full": ("ln_cov", {"psi_cov": "full"}),
        "glasso": ("ln_cov", {"psi_cov": "glasso", "glasso_lambda": 10.0}),
    }
    for latent_re in ("none", "amortized"):
        conditioner = "none" if latent_re == "none" else "mlp"
        re_label = "nore" if latent_re == "none" else "remlp"
        for decoder, overrides in ltn_decoders.items():
            slug = f"decoder_ltn_{decoder}_{re_label}_nogate_xattn1_mrvi001"
            add("decoder", slug, "ltn", "nogate", "xattn1", 0.01,
                latent_re=latent_re, conditioner=conditioner,
                decoder=decoder, overrides=overrides)
        for decoder, (model, overrides) in ln_decoders.items():
            slug = f"decoder_ln_{decoder}_{re_label}_nogate_xattn1_mrvi001"
            add("decoder", slug, "ln", "nogate", "xattn1", 0.01,
                latent_re=latent_re, conditioner=conditioner,
                decoder=decoder, overrides=overrides, model_override=model)

    # 24 capacity cells: isolate decoder depth, width and latent dimension from
    # the base 256 x 4 x L16 architecture represented by the core block.
    capacities = {
        "shallow": {"hidden": 256, "n_layers": 1, "latent_dim": 16},
        "wide": {"hidden": 512, "n_layers": 4, "latent_dim": 16},
        "latent32": {"hidden": 256, "n_layers": 4, "latent_dim": 32},
    }
    for family in FAMILIES:
        for gate in GATES:
            for architecture, overrides in capacities.items():
                slug = (f"capacity_{family}_{gate}_{architecture}_"
                        "xattn1_mrvi001")
                add("capacity", slug, family, gate, "xattn1", 0.01,
                    decoder=architecture, overrides=overrides)

    # 24 multinomial-total cells.  The N=100,000 control is already represented
    # in the core block; these arms alter only the fixed resampling/generation
    # depth, not the full-cohort taxon filter or the 20k training-row selection.
    for family in FAMILIES:
        for gate in GATES:
            for count_depth in (500, 5_000, 20_000):
                slug = (f"depth_{family}_{gate}_n{count_depth}_"
                        "xattn1_mrvi001")
                add("count_depth", slug, family, gate, "xattn1", 0.01,
                    decoder=f"multinomial_n{count_depth}",
                    overrides={"count_depth": count_depth})

    # 8 focused seed-robustness cells for the two tree likelihoods.  Seed 42 is
    # the matched control throughout the core block; 7 and 2026 jointly change
    # the seeded 20k training-row subset, train/validation split, initialization,
    # and multinomial resampling exactly as an end-to-end replication should.
    for family in ("ltn", "dtm"):
        for gate in GATES:
            for seed in (7, 2026):
                slug = (f"seed_{family}_{gate}_seed{seed}_n100000_"
                        "xattn1_mrvi001")
                add("seed", slug, family, gate, "xattn1", 0.01,
                    decoder="base", overrides={"seed": seed})

    if len(pending) != EXPECTED_COUNT:
        raise RuntimeError(
            f"catalog construction produced {len(pending)} cells; "
            f"EXPECTED_COUNT={EXPECTED_COUNT}")

    entries = []
    for index, (slug, cfg, axes) in enumerate(pending):
        filename = f"hmc_qc_{index:03d}_{slug}.json"
        entries.append(Entry(index, filename, cfg, axes))
    return entries


def _validate_one(path: Path, cfg: dict) -> None:
    name = path.name
    assert name.startswith("hmc_qc_"), f"not an HMC-QC filename: {path}"
    assert "hmc_denovo" not in name, f"raw hmc_denovo cohort in filename: {path}"
    assert cfg.get("cohort") == "hmc_qc", f"wrong cohort marker: {path}"
    assert cfg.get("loader") == "hmc", f"wrong loader: {path}"
    assert cfg.get("data_dir") == "hmc_data", f"wrong data_dir: {path}"
    assert cfg.get("sample_type") == "stool", f"wrong sample type: {path}"
    assert cfg.get("sample_type_exclude") == NON_STOOL_SITE_KEYWORDS, path
    assert cfg.get("min_depth") == 5000, path
    assert cfg.get("min_richness") == 10, path
    assert cfg.get("min_study_samples") == 100, path
    assert cfg.get("min_prevalence") == 0.15, path
    assert cfg.get("batch_col") == "project", path
    assert cfg.get("tree_mode") == "denovo", path
    assert cfg.get("tree_path") == "assets/hmc_denovo_tree.nwk", path
    assert cfg.get("exact_taxa_filter") is True, path
    assert cfg.get("exclude_fully_unclassified_taxa") is True, path
    assert cfg.get("require_all_tree_taxa") is True, path
    assert cfg.get("subsample") == 20000, path
    assert "max_samples" not in cfg, path
    assert "include_studies" not in cfg, path
    assert cfg.get("seed") in {7, 42, 2026}, path
    assert cfg.get("count_depth") in {500, 5_000, 20_000, 100_000}, path
    assert cfg.get("beta") == 0.25, path
    assert cfg.get("beta_schedule") == "linear", path
    assert cfg.get("kl_warmup") == 40, path
    assert cfg.get("model") in {"tree", "dm_tree", "dm_flat", "flat", "ln_cov"}, path
    assert cfg.get("uz_type") in UZ_TYPES, path
    if cfg["uz_type"] in ("xattn1", "mhattn"):
        assert cfg.get("uz_kwargs", {}).get("n_ctx") == 4, path
    assert cfg.get("zero_inflated") in (True, False), path
    assert cfg.get("zi_mode") == "per_sample", path
    assert cfg.get("zi_gate_source") == "decoder", path
    assert cfg.get("zi_objective") == "legacy_presence", path
    assert cfg.get("latent_batch_re_mode") in {"none", "amortized"}, path
    assert cfg.get("latent_batch_re_conditioner") in {"mlp", "uz"}, path
    weight = float(cfg.get("kl_z_weight", -1))
    assert weight in {0.0, 0.01, 0.10}, path
    assert cfg.get("loss_mode") == ("elbo" if weight == 0 else "elbo_mrvi"), path
    out = Path(cfg["out_dir"])
    assert out.parent.as_posix() == "outputs/gold/hmc_qc", path
    assert out.name.startswith("hmc_qc_zoo_20260824_"), path
    assert "hmc_denovo" not in cfg["out_dir"], path


def _manifest_text(entries: list[Entry]) -> str:
    columns = [
        "task_index", "filename", "block", "family", "model", "gate",
        "uz_type", "latent_batch_re_mode", "latent_batch_re_conditioner",
        "mrvi_weight", "decoder", "hidden", "n_layers", "latent_dim",
        "count_depth", "seed", "out_dir",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for entry in entries:
        writer.writerow({"task_index": entry.index, "filename": entry.filename,
                         **entry.axes})
    return buf.getvalue()


def _readme_text(entries: list[Entry]) -> str:
    last = len(entries) - 1
    return f"""# HMC-QC latent model zoo (2026-08-24)

This immutable catalog contains {len(entries)} HMC-QC-only training tasks
(`0-{last}`). It does not contain the historical `hmc_denovo` cohort.

The multinomial total/depth arm compares N=500, 5,000, 20,000, and 100,000
while holding the cohort/tree definition fixed. The core seed is 42; focused
LTN/DTM replications additionally use seeds 7 and 2026.

The filename `assets/hmc_denovo_tree.nwk` describes how the broad Greengenes2
tree asset was inferred. At runtime the HMC loader selects taxa on the exact
post-QC cohort, excludes the fully unclassified all-NA column, requires every
selected taxon to be covered by the asset, and prunes the tree to exactly those
taxa. The 20,000-row cap applies only after that full-cohort tree definition.

Local preflight:

```bash
bash experiments/preflight_hmc_qc_zoo.sh
```

After the user runs `./sync_to_dsi.sh`, submit from `~/microbiome`:

```bash
bash experiments/preflight_hmc_qc_zoo.sh
sbatch experiments/hmc_qc_zoo_20260824.sbatch
```

After all {len(entries)} checkpoints finish, run the prior-only, zoo-filtered
evaluation array:

```bash
sbatch experiments/hmc_qc_zoo_20260824_eval.sbatch
```

Do not add, remove, or edit JSON files in this directory while the array is in
flight; each task resolves its config from the sorted immutable catalog.
"""


def _write_immutable(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError(
                f"refusing to overwrite changed immutable catalog file: {path}")
        return
    path.write_text(text)


def write_catalog(directory: Path, entries: list[Entry], extend_existing=False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    expected = {entry.filename for entry in entries}
    stale = {p.name for p in directory.glob("*.json")} - expected
    if stale:
        raise RuntimeError(
            "refusing to mutate a catalog with stale JSON files: "
            + ", ".join(sorted(stale)[:5]))
    # ``--extend-existing`` is deliberately append-only: it exists for adding a
    # requested factor before submission, but it still refuses to alter any JSON
    # that was already materialized.  Once the catalog is on DSI, omit this flag.
    if extend_existing:
        by_name = {entry.filename: entry for entry in entries}
        for path in directory.glob("*.json"):
            expected_text = json.dumps(by_name[path.name].config, indent=2,
                                       sort_keys=True) + "\n"
            if path.read_text() != expected_text:
                raise RuntimeError(
                    f"refusing to alter existing config while extending: {path}")
    for entry in entries:
        text = json.dumps(entry.config, indent=2, sort_keys=True) + "\n"
        _write_immutable(directory / entry.filename, text)
    manifest_text = _manifest_text(entries)
    readme_text = _readme_text(entries)
    if extend_existing:
        (directory / "MANIFEST.csv").write_text(manifest_text)
        (directory / "README.md").write_text(readme_text)
    else:
        _write_immutable(directory / "MANIFEST.csv", manifest_text)
        _write_immutable(directory / "README.md", readme_text)
    print(f"wrote/verified {len(entries)} immutable configs in {directory}")


def validate_catalog(directory: Path, entries: list[Entry]) -> None:
    expected = {entry.filename: entry for entry in entries}
    actual = {p.name: p for p in directory.glob("*.json")}
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"catalog membership mismatch: missing={missing[:5]} "
                           f"extra={extra[:5]}")

    seen_out = set()
    seen_semantic = set()
    for filename, entry in expected.items():
        path = actual[filename]
        cfg = json.loads(path.read_text())
        _validate_one(path, cfg)
        if cfg != entry.config:
            raise RuntimeError(f"config differs from deterministic catalog: {path}")
        if cfg["out_dir"] in seen_out:
            raise RuntimeError(f"duplicate out_dir: {cfg['out_dir']}")
        seen_out.add(cfg["out_dir"])
        digest = _semantic_digest(cfg)
        if digest in seen_semantic:
            raise RuntimeError(f"duplicate semantic config: {path}")
        seen_semantic.add(digest)

    manifest = directory / "MANIFEST.csv"
    readme = directory / "README.md"
    if not manifest.exists() or manifest.read_text() != _manifest_text(entries):
        raise RuntimeError(f"manifest missing or stale: {manifest}")
    if not readme.exists() or readme.read_text() != _readme_text(entries):
        raise RuntimeError(f"README missing or stale: {readme}")
    print(f"PASS: {len(entries)} immutable HMC-QC-only configs; task range "
          f"0-{len(entries) - 1}")


def check_data_tree(entries: list[Entry]) -> None:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from treevae.loader import load_bundle

    bundle = load_bundle(entries[0].config, ROOT)
    K = int(bundle["K"])
    if len(bundle["taxa"]) != K or len(set(bundle["taxa"])) != K:
        raise RuntimeError("returned HMC-QC taxa are missing or duplicated")
    if tuple(bundle["left_mask"].shape) != (K - 1, K):
        raise RuntimeError("left tree mask is not a binary K-leaf transform")
    if tuple(bundle["parent_mask"].shape) != (K - 1, K):
        raise RuntimeError("parent tree mask is not a binary K-leaf transform")
    print("PASS: real-data HMC-QC tree check — "
          f"N={len(bundle['dataset'])}, K={K}, nodes={bundle['n_nodes']}, "
          f"batches={bundle['n_batches']}; tree leaves exactly match model taxa")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--extend-existing", action="store_true",
                        help="append new deterministic cells before submission; "
                             "never changes an existing JSON")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--validate-one", type=Path,
                        help="validate one selected task at Slurm runtime")
    parser.add_argument("--check-data-tree", action="store_true",
                        help="scan the real HMC data and prove tree/data alignment")
    args = parser.parse_args()

    entries = build_entries()
    directory = args.catalog.resolve()
    if args.validate_one:
        path = args.validate_one.resolve()
        _validate_one(path, json.loads(path.read_text()))
        print(f"PASS: HMC-QC runtime contract for {path.name}")
    if args.write:
        write_catalog(directory, entries, extend_existing=args.extend_existing)
    if args.validate:
        validate_catalog(directory, entries)
    if args.check_data_tree:
        check_data_tree(entries)
    if not any((args.write, args.validate, args.validate_one, args.check_data_tree)):
        parser.error("choose --write, --validate, --validate-one, or --check-data-tree")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""HMC-QC sparsity/richness robustness sweep: LN and LTN x gating x temperature.

The question this answers
------------------------
LN and LTN are the two families with NO sparsity mechanism of their own.  LN is a
point decoder on the flat logits; LTN decodes a stochastic psi but, as
``combined4_ltn_sparsity_playground.ipynb`` shows, a Gaussian on psi cannot put
mass at the split boundaries and so under-produces zeros ~4x.  Both therefore lean
on the zero-inflation gate.  This sweep asks how robust that dependence is along
two axes at once:

* **gating** -- ``nogate`` / ``per_sample`` (learned) / ``batch_wide``
  (deterministic presence table) / ``batch_binom`` (empirical detection frequency).
* **temperature**, via EITHER of the two controls the codebase actually has
  (``--axis``).  There is no likelihood-tempering parameter, so:

  - ``--axis depth`` varies ``count_depth``.  Depth sets the sharpness of the count
    likelihood: at 1e5 the multinomial/binomial term is ~200x its size at 500, so
    reconstruction dominates the KL and the decoder is pushed near-deterministic.
    But depth is CONFOUNDED -- it also changes the observed counts, and a 500-read
    sample genuinely carries less information than a 100k-read one.
  - ``--axis beta`` varies ``beta``, the KL weight, at a fixed depth of 20,000.
    Same data, same counts; only the objective's balance moves.  This is the clean
    control, and crossing it against the depth axis separates "the likelihood got
    sharper" from "the data got richer".

  The two axes INTERSECT at (depth 20000, beta 0.25): those 8 cells are generated
  in both catalogs on purpose, as a cross-sweep anchor and a cluster-side
  determinism check.

Both axes act on the same thing -- where per-sample zeros come from -- so crossing
them is the point: a gate that only helps at one temperature is not a fix.

Cohort
------
Exactly the HMC-QC cohort of ``build_hmc_qc_zoo.py``: its ``_base_config`` is
imported rather than copied, so the QC filters, tree asset, taxon selection and
the 20k training cap cannot drift from the zoo they should be comparable to.

Note on the cohort lock
-----------------------
``gold.sbatch``'s ``REQUIRE_COHORT=hmc_qc`` runs ``build_hmc_qc_zoo.py
--validate-one``, which asserts ``zi_mode == "per_sample"`` and an
``hmc_qc_zoo_20260824_*`` out_dir.  This sweep varies ``zi_mode`` by design and
writes elsewhere, so it must be submitted WITHOUT that lock.  ``--validate`` below
performs the equivalent cohort checks instead.

Usage
-----
    python experiments/build_hmcqc_sparsity_sweep.py --axis depth --write
    python experiments/build_hmcqc_sparsity_sweep.py --axis beta  --write
    python experiments/build_hmcqc_sparsity_sweep.py --axis beta  --validate
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from build_hmc_qc_zoo import (  # noqa: E402
    NON_STOOL_SITE_KEYWORDS, _base_config, _model_config, _mrvi_config, _uz_config,
)

CATALOGS = {"depth": ROOT / "configs" / "treevae" / "sweep_hmcqc_sparsity",
            "beta":  ROOT / "configs" / "treevae" / "sweep_hmcqc_sparsity_beta"}

#: The two families with no intrinsic sparsity mechanism.
FAMILIES = ("ltn", "ln")

#: Gate settings. "nogate" leaves the model with no zero mechanism at all --
#: that is the control the other three are measured against.
GATES = {
    "nogate":      {"zero_inflated": False, "zi_mode": "per_sample"},
    "persample":   {"zero_inflated": True,  "zi_mode": "per_sample"},
    "batchwide":   {"zero_inflated": True,  "zi_mode": "batch_wide"},
    "batchbinom":  {"zero_inflated": True,  "zi_mode": "batch_binom"},
}

#: Temperature ladder A -- read depth. These four are the ladder
#: build_hmc_qc_zoo's validator sanctions, so cells stay comparable to the zoo.
DEPTHS = (500, 5_000, 20_000, 100_000)

#: Temperature ladder B -- KL weight, at a fixed mid-ladder depth. 0.25 is the
#: HMC-QC zoo's own beta, so that column reproduces the depth sweep's d20000 column.
BETAS = (0.05, 0.25, 1.0, 4.0)
BETA_AXIS_DEPTH = 20_000

UZ_TYPE = "mhattn"          # the project default conditioner; held fixed
SEED = 42


def build_entries(axis: str = "depth") -> list[tuple[str, dict]]:
    """axis="depth": vary count_depth at beta 0.25.
       axis="beta":  vary beta at count_depth 20000."""
    ladder = DEPTHS if axis == "depth" else BETAS
    out: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for family in FAMILIES:
        for gate_name, gate_cfg in GATES.items():
            for step in ladder:
                cfg = _base_config()
                cfg.update(_model_config(family))
                cfg.update(_uz_config(UZ_TYPE))
                cfg.update(_mrvi_config(0.0))          # plain ELBO
                cfg.update(copy.deepcopy(gate_cfg))
                cfg["seed"] = SEED
                cfg["latent_batch_re_mode"] = "none"
                cfg["latent_batch_re_conditioner"] = "mlp"
                if axis == "depth":
                    cfg["count_depth"] = step
                    tag = f"d{step}"
                else:
                    cfg["count_depth"] = BETA_AXIS_DEPTH
                    cfg["beta"] = step
                    # beta_schedule/kl_warmup stay fixed, so only the TARGET moves.
                    tag = "b" + f"{step:g}".replace(".", "p")

                slug = f"hmc_qc_sparsity_{family}_{gate_name}_{tag}"
                if slug in seen:
                    raise RuntimeError(f"duplicate cell {slug}")
                seen.add(slug)
                coh = "hmc_qc_sparsity" if axis == "depth" else "hmc_qc_sparsity_beta"
                cfg["out_dir"] = f"outputs/gold/{coh}/{slug}"
                cfg["_comment"] = (
                    "HMC-QC sparsity/richness robustness sweep, temperature axis "
                    f"'{axis}'. Family {family} x gate {gate_name} x "
                    f"count_depth {cfg['count_depth']} x beta {cfg['beta']}. Cohort "
                    "block is imported from build_hmc_qc_zoo._base_config so the "
                    "QC filters, tree asset and 20k training cap match the zoo. "
                    "Submit WITHOUT REQUIRE_COHORT=hmc_qc: that validator pins "
                    "zi_mode=per_sample, which this sweep varies on purpose."
                )
                out.append((slug, cfg))
    return out


def _validate_one(slug: str, cfg: dict) -> None:
    """The cohort assertions REQUIRE_COHORT would have made, minus the zi lock."""
    ref = _base_config()
    for key in ("cohort", "loader", "data_dir", "sample_type", "min_depth",
                "min_richness", "min_study_samples", "min_prevalence", "batch_col",
                "tree_mode", "tree_path", "exact_taxa_filter",
                "exclude_fully_unclassified_taxa", "require_all_tree_taxa",
                "subsample"):
        assert cfg.get(key) == ref[key], f"{slug}: {key} drifted from the HMC-QC block"
    assert cfg["sample_type_exclude"] == NON_STOOL_SITE_KEYWORDS, slug
    assert "max_samples" not in cfg and "include_studies" not in cfg, slug
    assert "hmc_denovo" not in cfg["out_dir"], f"{slug}: raw hmc_denovo cohort"
    assert cfg["model"] in {"tree", "flat"}, f"{slug}: unexpected model {cfg['model']}"
    assert cfg["count_depth"] in DEPTHS, slug
    assert cfg["beta"] in BETAS, slug
    assert cfg["beta_schedule"] == "linear" and cfg["kl_warmup"] == 40, slug
    assert cfg["zi_mode"] in {"per_sample", "batch_wide", "batch_binom"}, slug
    assert cfg["loss_mode"] == "elbo", slug
    assert cfg["seed"] == SEED, slug
    # batch_wide / batch_binom read precomputed per-batch tables, so they are only
    # meaningful with the gate actually on.
    if cfg["zi_mode"] != "per_sample":
        assert cfg["zero_inflated"] is True, f"{slug}: {cfg['zi_mode']} with gate off"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", choices=("depth", "beta"), default="depth",
                    help="which temperature control to vary (see module docstring)")
    ap.add_argument("--catalog", type=Path, default=None,
                    help="override the per-axis default catalog directory")
    ap.add_argument("--write", action="store_true", help="write the config files")
    ap.add_argument("--validate", action="store_true",
                    help="check the catalog on disk against the builder")
    ap.add_argument("--list", action="store_true", help="print the matrix and exit")
    args = ap.parse_args()

    entries = build_entries(args.axis)
    if args.catalog is None:
        args.catalog = CATALOGS[args.axis]

    if args.list or not (args.write or args.validate):
        ladder = DEPTHS if args.axis == "depth" else BETAS
        print(f"axis={args.axis}  ->  {args.catalog}")
        print(f"{len(entries)} cells = {len(FAMILIES)} families x "
              f"{len(GATES)} gates x {len(ladder)} {args.axis} steps")
        for slug, cfg in entries:
            print(f"  {slug:44s} model={cfg['model']:5s} gate={cfg['zero_inflated']!s:5s} "
                  f"zi_mode={cfg['zi_mode']:11s} depth={cfg['count_depth']:>6d} "
                  f"beta={cfg['beta']:g}")
        return

    if args.write:
        args.catalog.mkdir(parents=True, exist_ok=True)
        for slug, cfg in entries:
            _validate_one(slug, cfg)
            (args.catalog / f"{slug}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"wrote {len(entries)} configs to {args.catalog}")

    if args.validate:
        on_disk = sorted(p.stem for p in args.catalog.glob("*.json"))
        expected = sorted(slug for slug, _ in entries)
        assert on_disk == expected, (
            f"catalog mismatch\n  on disk: {set(on_disk) ^ set(expected)}")
        for slug, _cfg in entries:
            _validate_one(slug, json.loads((args.catalog / f"{slug}.json").read_text()))
        print(f"validated {len(entries)} configs in {args.catalog}")


if __name__ == "__main__":
    main()

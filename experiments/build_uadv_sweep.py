#!/usr/bin/env python
"""u-space adversarial batch-invariance sweep (ABACO-style, model.u_adv_loss).

Sweeps ``u_adv_weight`` in {0 (control), 0.1, 1.0, 10.0} across every model
family the active GOLD matrix actually trains per cohort (tree/LTN, flat/LN,
dm_tree/DTM -- dm_flat/DM and mbgan are NOT in the active GOLD roster: mbgan
has no encoder/u at all, so u_adv does not apply to it either) on the same
three cmd cohorts (combined4, disease_nonnewborn, healthy_nonnewborn). elbo
only (not elbo_mrvi) -- this axis targets u, not the z-space penalty elbo_mrvi
already adds, so crossing them is a separate question not asked here.
3 cohorts x 3 models x 4 weights = 36 cells.

Base configs
------------
Each cell is the matching cohort+family GOLD elbo cell
(configs/treevae/gold/<cohort>_{ltn,ln,dtm,dm}_iid_elbo.json -- dm_flat's GOLD
tag is "dm"), with ONLY u_adv_weight (+u_adv_hidden/u_adv_grl_lambda at their
defaults, left silent) overlaid. The weight=0 arm is a live CONTROL, not a
placeholder: it is the exact GOLD cell, re-run under this sweep's own naming so
every arm (including "off") shares one seed/epoch budget/eval pass.

Why this is worth measuring at all: the project's own conditioning contract
claims u is batch-corrected "by construction" (encoder FiLM + u->z residual),
but the dashboard's classifier-test page already documents cases where that
does not hold in practice (LTN's u read at 13.5x chance on
healthy_nonnewborn -- CLAUDE.md, "Why LTN is not the gold standard"). This
sweep asks whether an explicit adversarial penalty closes that gap, and at
what weight it starts costing reconstruction fidelity (h2) to do so.

Usage
-----
    python experiments/build_uadv_sweep.py --write
    python experiments/build_uadv_sweep.py --validate
    python experiments/build_uadv_sweep.py --list
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "configs" / "treevae" / "sweep_uadv"
GOLD = ROOT / "configs" / "treevae" / "gold"

COHORTS = ("combined4", "disease_nonnewborn", "healthy_nonnewborn")
#: sweep tag -> model type. dm_flat has no GOLD cell to base off (it is not
#: in the active per-cohort roster); mbgan has no encoder/u at all.
FAMILIES = {"ltn": "tree", "ln": "flat", "dtm": "dm_tree"}
#: 0.0 is a live control (the exact GOLD cell), not a placeholder.
WEIGHTS = (0.0, 0.1, 1.0, 10.0)


def build_entries() -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for cohort in COHORTS:
        for fam_tag, model in FAMILIES.items():
            base_path = GOLD / f"{cohort}_{fam_tag}_iid_elbo.json"
            if not base_path.exists():
                raise FileNotFoundError(f"missing GOLD base: {base_path}")
            base = json.loads(base_path.read_text())
            assert base["model"] == model, (base_path, base["model"], model)
            for weight in WEIGHTS:
                cfg = copy.deepcopy(base)
                cfg["u_adv_weight"] = weight
                wtag = f"w{weight:g}".replace(".", "p")
                slug = f"{cohort}_uadv_{fam_tag}_{wtag}"
                if slug in seen:
                    raise RuntimeError(f"duplicate cell {slug}")
                seen.add(slug)
                cfg["out_dir"] = f"outputs/gold/uadv/{slug}"
                cfg["_comment"] = (
                    f"u-space adversarial batch-invariance sweep, model={model} "
                    f"u_adv_weight={weight}. Base = GOLD cell {base_path.name}, "
                    "only u_adv_weight overlaid (u_adv_hidden/u_adv_grl_lambda "
                    "left at their class defaults: 64, 1.0). weight=0.0 is a "
                    "live re-run of the GOLD cell, not a placeholder -- see "
                    "module docstring. See CLAUDE.md 'Adversarial "
                    "batch-invariance penalty on u'."
                )
                out.append((slug, cfg))
    return out


def _validate_one(slug: str, cfg: dict) -> None:
    assert cfg["model"] in FAMILIES.values(), f"{slug}: unexpected model {cfg['model']}"
    assert cfg["u_adv_weight"] in WEIGHTS, slug
    assert cfg["loss_mode"] == "elbo", slug
    for key in ("u_adv_hidden", "u_adv_n_layers", "u_adv_grl_lambda"):
        assert key not in cfg, f"{slug}: {key} should stay silent (class default)"
    assert cfg["count_depth"] == "n_reads", slug
    assert "outputs/gold/uadv/" in cfg["out_dir"], slug


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=CATALOG)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    entries = build_entries()

    if args.list or not (args.write or args.validate):
        print(f"{len(entries)} cells = {len(COHORTS)} cohorts x {len(FAMILIES)} models x "
              f"{len(WEIGHTS)} weights")
        for slug, cfg in entries:
            print(f"  {slug:36s} model={cfg['model']:8s} u_adv_weight={cfg['u_adv_weight']}")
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
        assert on_disk == expected, f"catalog mismatch\n  diff: {set(on_disk) ^ set(expected)}"
        for slug, _cfg in entries:
            _validate_one(slug, json.loads((args.catalog / f"{slug}.json").read_text()))
        print(f"validated {len(entries)} configs in {args.catalog}")


if __name__ == "__main__":
    main()

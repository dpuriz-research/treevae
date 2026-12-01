#!/usr/bin/env python
"""Inventory and validate configs for the active model families.

The original factorial generator mixed the main study with many retired model
families. Its exact source and generated legacy configs are recoverable under
``archive/legacy_20260823_model_prune``. The surviving JSON configs are now the
experiment catalog; this tool guards that catalog's active-model boundary.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_ROOT = ROOT / "configs" / "treevae"
ACTIVE_MODELS = frozenset({"tree", "flat", "dm_tree", "dm_flat",
                           "ltn_cov", "ln_cov", "pln", "pln_tree", "mbgan"})
TRAINER = {
    "tree": "experiments/train_treevae.py",
    "flat": "experiments/train_treevae.py",
    "dm_tree": "experiments/train_treevae.py",
    "dm_flat": "experiments/train_treevae.py",
    "ltn_cov": "experiments/train_treevae.py",
    "ln_cov": "experiments/train_treevae.py",
    "pln": "experiments/train_treevae.py",
    "pln_tree": "experiments/train_treevae.py",
    "mbgan": "experiments/train_mbgan.py",
}


def read_catalog(config_root: Path):
    records = []
    errors = []
    for path in sorted(config_root.rglob("*.json")):
        try:
            config = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{path}: {exc}")
            continue
        model = config.get("model", "tree")
        if model not in ACTIVE_MODELS:
            errors.append(f"{path}: inactive model {model!r}")
        records.append((path, model, config))
    return records, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, default=DEFAULT_CONFIG_ROOT)
    parser.add_argument("--model", choices=sorted(ACTIVE_MODELS),
                        help="show paths for one active model")
    parser.add_argument("--validate", action="store_true",
                        help="exit non-zero on malformed or inactive configs")
    args = parser.parse_args()

    records, errors = read_catalog(args.config_root.resolve())
    counts = Counter(model for _path, model, _config in records)
    directories = defaultdict(Counter)
    for path, model, _config in records:
        relative = path.relative_to(args.config_root.resolve())
        experiment_set = relative.parts[0] if len(relative.parts) > 1 else "."
        directories[experiment_set][model] += 1

    print(f"config root: {args.config_root.resolve()}")
    print(f"active configs: {sum(counts.values())}")
    print("by model: " + ", ".join(f"{key}={counts[key]}" for key in sorted(counts)))
    print(f"experiment sets: {len(directories)}")

    if args.model:
        for path, model, _config in records:
            if model == args.model:
                print(path.relative_to(ROOT))

    if errors:
        print("\nvalidation errors:")
        for error in errors:
            print(f"  {error}")
        if args.validate:
            raise SystemExit(1)
    elif args.validate:
        print("validation: OK")


if __name__ == "__main__":
    main()

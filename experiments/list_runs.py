#!/usr/bin/env python
"""
list_runs.py — inventory of every run the DASHBOARD will show.

Mirrors ``dashboard/lib/models.find_model_runs`` exactly: a run is discoverable
iff ``outputs/**/best_model.pt`` exists and loads. Use it to see what actually
came down from the cluster before opening the dashboard, and to spot which cells
of the matrix are still missing.

    python experiments/list_runs.py                 # group by cohort
    python experiments/list_runs.py --by model      # group by model type
    python experiments/list_runs.py --missing       # matrix cells with NO run yet
    python experiments/list_runs.py --csv out.csv   # dump the table
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

CONFIG_SETS = ("gold", "sweep_arch", "sweep_niid")


def discover(outputs: Path):
    """Every run dir with a loadable best_model.pt — the dashboard's own rule."""
    import torch
    runs = []
    if not outputs.exists():
        return runs
    for ckpt in sorted(outputs.rglob("best_model.pt")):
        try:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        except Exception as e:                      # corrupt / partial transfer
            runs.append(dict(name=str(ckpt.parent.relative_to(outputs)),
                             model="<unreadable>", err=str(e)[:60]))
            continue
        cfg = ck.get("config", {}) or {}
        runs.append(dict(
            name=str(ckpt.parent.relative_to(outputs)),
            model=ck.get("model_type", cfg.get("model", "?")),
            loss=cfg.get("loss_mode", "-"),
            uz=cfg.get("uz_type", "-"),
            sample_mode=cfg.get("sample_mode", "-"),
            zi=("on/" + cfg.get("zi_mode", "per_sample")) if cfg.get("zero_inflated") else "off",
            K=ck.get("K", "?"),
            n_batches=ck.get("n_batches", "?"),
            n_levels=ck.get("n_levels", "?"),
            source=cfg.get("loader", "cmd"),
            trained=datetime.fromtimestamp(ckpt.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
            err="",
        ))
    return runs


def expected():
    """Every config across all three sets -> its out_dir, so we can diff."""
    exp = {}
    for s in CONFIG_SETS:
        d = ROOT / "configs" / "treevae" / s
        for f in sorted(d.glob("*.json")):
            cfg = json.loads(f.read_text())
            exp[cfg["out_dir"].replace("outputs/", "", 1)] = (s, f.stem, cfg["model"])
    return exp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--by", choices=["cohort", "model", "set"], default="cohort")
    ap.add_argument("--missing", action="store_true",
                    help="list matrix cells with no run on disk yet")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    outputs = Path(args.outputs)
    runs = discover(outputs)
    exp = expected()

    if not runs:
        print(f"No runs found under {outputs}.")
        print("  The dashboard needs outputs/**/best_model.pt.")
        print("  Pull them from the cluster first:  ./sync_from_dsi.sh")
        if exp:
            print(f"\n  {len(exp)} configs are defined and would produce runs at:")
            for k in list(exp)[:3]:
                print(f"    outputs/{k}")
            print("    ...")
        return 0

    bad = [r for r in runs if r["err"]]
    good = [r for r in runs if not r["err"]]

    key = {"cohort": lambda r: r["name"].split("/")[1] if r["name"].count("/") >= 1 else r["name"].split("/")[0],
           "model":  lambda r: r["model"],
           "set":    lambda r: exp.get(r["name"], ("(not in any config set)",))[0]}[args.by]

    groups = defaultdict(list)
    for r in good:
        groups[key(r)].append(r)

    print(f"{len(good)} dashboard-visible runs under {outputs}"
          + (f"  ({len(bad)} unreadable)" if bad else ""))
    for g in sorted(groups):
        rs = groups[g]
        print(f"\n  {g}  [{len(rs)}]")
        print(f"      {'run':<44}{'model':<10}{'loss':<11}{'uz':<10}{'sample':<8}"
              f"{'gate':<15}{'K':>5}{'btch':>6}  trained")
        for r in sorted(rs, key=lambda x: x["name"]):
            print(f"      {r['name'].split('/')[-1]:<44}{r['model']:<10}{r['loss']:<11}"
                  f"{r['uz']:<10}{r['sample_mode']:<8}{r['zi']:<15}"
                  f"{str(r['K']):>5}{str(r['n_batches']):>6}  {r['trained']}")

    if bad:
        print("\n  UNREADABLE checkpoints (partial transfer? re-sync these):")
        for r in bad:
            print(f"      {r['name']}  — {r['err']}")

    print("\n  by model:", dict(Counter(r["model"] for r in good)))
    print("  by loss :", dict(Counter(r["loss"] for r in good)))

    have = {r["name"] for r in good}
    miss = {k: v for k, v in exp.items() if k not in have}
    print(f"\n  matrix coverage: {len(exp) - len(miss)}/{len(exp)} configs have a run")
    if args.missing and miss:
        print("\n  MISSING (config defined, no best_model.pt on disk):")
        for k in sorted(miss):
            s, tag, model = miss[k]
            print(f"      [{s:<10}] {tag:<48} {model}")

    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(good[0].keys()))
            w.writeheader(); w.writerows(good)
        print(f"\n  wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

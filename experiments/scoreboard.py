#!/usr/bin/env python
"""
scoreboard.py — rank runs by RDR h^2 (and MMD^2) within each cohort.

Reads the metrics.json that experiments/score_one.py writes into every run dir
(produce them all with experiments/score_all.sh).

h^2 = squared Hellinger distance between the real density p and the 50/50
real/generated mixture m (Xu, Wei & Ma, arXiv 2510.25507). Bounded [0, 0.293];
LOWER IS BETTER, 0 = the generated distribution is indistinguishable from real.

    python experiments/scoreboard.py                  # winner per cohort + full table
    python experiments/scoreboard.py --set core       # restrict to one config set
    python experiments/scoreboard.py --by uz          # rank the architecture sweep
    python experiments/scoreboard.py --by sample_mode # rank the non-iid sweep
    python experiments/scoreboard.py --csv board.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRIC = "rdr_hellinger2_equal_batch"     # the headline h^2
MAX_H2 = 0.29289321881345254              # 1 - 1/sqrt(2): disjoint supports


def load(outputs: Path, metrics_name: str = "metrics.json") -> pd.DataFrame:
    import torch
    rows = []
    for mj in sorted(outputs.rglob(metrics_name)):
        try:
            m = json.loads(mj.read_text())
        except Exception:
            continue
        run = mj.parent
        ck = run / "best_model.pt"
        cfg, mt = {}, "?"
        if ck.exists():
            try:
                c = torch.load(ck, map_location="cpu", weights_only=False)
                cfg, mt = c.get("config", {}) or {}, c.get("model_type", "?")
            except Exception:
                pass
        rel = run.relative_to(outputs)
        parts = rel.parts
        cohort = parts[1] if len(parts) > 2 else parts[0]
        name = run.name
        # which config set: arch/niid sweeps carry the tag in the name
        if "_arch_" in name:   cset = "arch"
        elif "_niid_" in name: cset = "niid"
        elif "_ops_" in name:  cset = "dedup"
        elif "_sigz_" in name: cset = "sigz"
        elif "ltnlr" in name or "ltnmn" in name: cset = "ltnlr"
        else:                  cset = "core"
        rows.append(dict(
            cohort=cohort, run=name, set=cset,
            model=mt,
            loss=cfg.get("loss_mode", "-"),
            uz=cfg.get("uz_type", "-"),
            sample_mode=cfg.get("sample_mode", "-"),
            h2=m.get(METRIC, float("nan")),
            h2_pooled=m.get("rdr_hellinger2_pooled", float("nan")),
            mmd2=m.get("mmd2_equal_batch", float("nan")),
            mean_r=m.get("rdr_mean_r_equal_batch", float("nan")),
            richness_ratio=m.get("richness_ratio_mean", float("nan")),
            shannon_ratio=m.get("shannon_ratio_mean", float("nan")),
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs" / "gold"))
    ap.add_argument("--set", choices=["core", "arch", "niid", "dedup", "ltnlr", "sigz", "all"],
                    default="all")
    ap.add_argument("--pair", action="store_true",
                    help="pair each one-per-subject run with its non-dedup twin "
                         "and report the h2 delta")
    ap.add_argument("--by", choices=["model", "uz", "sample_mode", "loss"],
                    default="model", help="what to rank within each cohort")
    ap.add_argument("--top", type=int, default=0, help="show only the top N per cohort")
    ap.add_argument("--gen-mode", choices=("prior", "vamp"), default="prior",
                    help="prior reads metrics.json (the default); vamp reads "
                         "metrics_vamp.json, written alongside it by score_zoo.py "
                         "--gen-mode vamp / docs/score_vamp_comparison.py -- the two "
                         "never overwrite each other, so both can be compared")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    metrics_name = "metrics.json" if args.gen_mode == "prior" else "metrics_vamp.json"
    df = load(Path(args.outputs), metrics_name)
    if df.empty:
        print(f"No {metrics_name} under {args.outputs}.")
        if args.gen_mode == "prior":
            print("  Generate them first:  bash experiments/score_all.sh 6")
        else:
            print("  Generate them first:  python experiments/score_zoo.py --gen-mode vamp ...")
        return 1
    if args.set != "all":
        df = df[df["set"] == args.set]
    df = df.dropna(subset=["h2"])
    if df.empty:
        print("No runs with a usable h2."); return 1

    print(f"RDR h^2 — squared Hellinger(real, 50/50 mixture).  LOWER IS BETTER.  gen_mode={args.gen_mode}")
    print(f"range [0, {MAX_H2:.3f}];  0 = indistinguishable, {MAX_H2:.3f} = disjoint supports")
    print("rich x / shan x = mean(gen/real) richness / Shannon per batch. 1.00 = matched.")
    print(f"{len(df)} scored runs" + (f"  (set={args.set})" if args.set != "all" else ""))

    print("\n" + "=" * 78)
    print(f"WINNER PER COHORT  (best h^2, ranked by {args.by})")
    print("=" * 78)
    best = df.loc[df.groupby("cohort")["h2"].idxmin()].sort_values("h2")
    print(f"  {'cohort':<20}{'winner':<40}{'h2':>10}{'MMD2':>10}{'rich x':>9}{'shan x':>9}")
    for _, r in best.iterrows():
        print(f"  {r.cohort:<20}{r.run:<40}{r.h2:>10.5f}{r.mmd2:>10.5f}"
              f"{r.richness_ratio:>9.2f}{r.shannon_ratio:>9.2f}")

    # richness/Shannon ratios: generated/real, so 1.00 = matched, >1 = generator
    # too diverse (richness) or too even (Shannon), <1 = too sparse/peaked.
    for cohort, g in df.groupby("cohort"):
        g = g.sort_values("h2")
        if args.top:
            g = g.head(args.top)
        print(f"\n--- {cohort}  [{len(g)} runs] ---")
        print(f"  {'run':<44}{'model':<10}{args.by:<11}{'loss':<11}{'h2':>10}{'MMD2':>10}"
              f"{'rich x':>9}{'shan x':>9}")
        for _, r in g.iterrows():
            print(f"  {r.run:<44}{r.model:<10}{str(r[args.by]):<11}{r.loss:<11}"
                  f"{r.h2:>10.5f}{r.mmd2:>10.5f}{r.richness_ratio:>9.2f}{r.shannon_ratio:>9.2f}")

    # axis summaries: median h2 per level, pooled across cohorts
    for axis in ("model", "uz", "sample_mode", "loss"):
        sub = df[df[axis] != "-"]
        if sub[axis].nunique() < 2:
            continue
        agg = (sub.groupby(axis)["h2"].agg(["median", "min", "count"])
               .sort_values("median"))
        print(f"\n=== median h^2 by {axis} (pooled across cohorts) ===")
        print(f"  {axis:<12}{'median h2':>12}{'best h2':>11}{'n':>5}")
        for k, r in agg.iterrows():
            print(f"  {str(k):<12}{r['median']:>12.5f}{r['min']:>11.5f}{int(r['count']):>5}")

    if args.pair:
        base = {r["run"]: r for _, r in df.iterrows() if "_ops_" not in r["run"]}
        print("\n" + "=" * 78)
        print("ONE-PER-SUBJECT vs its twin  (does the h^2 advantage survive dedup?)")
        print("=" * 78)
        print(f"  {'cohort':<20}{'model':<10}{'loss':<11}{'h2 base':>10}{'h2 dedup':>11}{'ratio':>8}")
        rows = []
        for _, r in df.iterrows():
            if "_ops_" not in r["run"]:
                continue
            twin = r["run"].replace("_ops_", "_").replace("_iid_", "_")
            b = base.get(twin)
            if b is None:
                continue
            rows.append((r["cohort"], r["model"], r["loss"], b["h2"], r["h2"]))
        for c, m, lm, hb, hd in sorted(rows, key=lambda x: x[4]):
            ratio = hd / hb if hb else float("nan")
            print(f"  {c:<20}{m:<10}{lm:<11}{hb:>10.5f}{hd:>11.5f}{ratio:>8.2f}x")
        if not rows:
            print("  (no dedup/base pairs matched by name)")

    if args.csv:
        df.sort_values(["cohort", "h2"]).to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

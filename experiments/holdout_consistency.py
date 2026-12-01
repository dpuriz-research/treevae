#!/usr/bin/env python
"""How consistent are the held-out seeds? A read-only report.

Reads every replicate in experiments/holdout_runs.tsv and its TEST scores
(metrics_{paper,cov,mmd}_test[<tail>].json) straight from the run dirs, so it
works before holdout_aggregate.py has run and on partially scored sweeps.

1. Seed noise per metric. Median coefficient of variation over cells, and the
   ICC: the share of score variance explained by the model arm rather than by
   the seed (1 = seeds agree perfectly, 0 = the arm adds nothing beyond seed
   noise). Computed within each table x cohort ("families") and each
   table x cohort x family ("within family"), median over groups.
2. Ranking stability on prior Bray-Curtis, the score every table selects on:
   - winner same in seed: share of seeds whose own winner is the seed-mean winner
   - Kendall's W across seeds (1 = the same ranking in every seed)
   - close calls: seed-mean winner beats the runner-up by less than seed noise
     (paired t over seeds below the two-sided 95% critical value; seeds pair
     because seed s holds out the same samples for every arm of a cohort)
   - same winner as in-sample: the seed-mean winner matches the winner in the
     source runs' in-sample metrics_paper.json
   The "families" level fixes each family at its seed-mean-best arm, then ranks
   families, the way the likelihood/selected tables do.

    $PY experiments/holdout_consistency.py
    $PY experiments/holdout_consistency.py --tail _T0.3_c0.01   # a tail arm
    ./experiments/py.sh experiments/holdout_consistency.py      # on DSI

Writes one row per group to outputs/holdout/_aggregate/seed_consistency[<tail>].csv.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import table_metrics as tm  # noqa: E402

SELECT = "gen_bray_curtis"
METRICS = {"gen_bray_curtis": "metrics_paper", "gt_bray_curtis": "metrics_paper",
           "gen_richness_rmse": "metrics_paper", "gt_richness_rmse": "metrics_paper",
           "gen_cov_offdiag": "metrics_cov", "gt_cov_offdiag": "metrics_cov",
           "gen_mmd2_clr": "metrics_mmd", "gt_mmd2_clr": "metrics_mmd",
           "batch_retained_u": "metrics_paper"}
MEASURE_TAG = {"metrics_cov": ("cov_measure", tm.COV_MEASURE),
               "metrics_mmd": ("mmd_measure", tm.MMD_MEASURE)}
#: two-sided 95% t critical values by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262}


def number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load(manifest: Path, base: Path, tail: str) -> pd.DataFrame:
    man = pd.read_csv(manifest, sep="\t", comment="#", dtype=str, keep_default_na=False)
    man["seed"] = man["seed"].astype(int)
    rows = []
    for r in man.itertuples():
        run = base / r.run_dir
        if not run.is_dir():
            continue
        rec = {}
        for stem in sorted(set(METRICS.values())):
            f = run / f"{stem}_test{tail}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            if d.get("eval_split") != "test" or d.get("holdout_seed") != r.seed:
                raise SystemExit(f"{f}: not a test score of seed {r.seed} "
                                 f"(eval_split={d.get('eval_split')!r}, holdout_seed={d.get('holdout_seed')!r})")
            tag = MEASURE_TAG.get(stem)
            if tag is not None and d.get(tag[0]) != tag[1]:
                continue                                  # an earlier measure
            rec.update({k: float(d[k]) for k, s in METRICS.items()
                        if s == stem and number(d.get(k))})
        if rec:
            rows.append({"source": r.source_run_dir, "tags": r.tags, "seed": r.seed, **rec})
    return pd.DataFrame(rows)


def in_sample(source: str, base: Path, tail: str) -> float:
    f = base / source / f"metrics_paper{tail}.json"
    if not f.exists():
        return math.nan
    v = json.loads(f.read_text()).get(SELECT)
    return float(v) if number(v) else math.nan


def matrix(sub: pd.DataFrame, key: str) -> pd.DataFrame:
    """Arms x seeds, complete. Keeps every arm on the seeds they all share; if
    that leaves fewer than two seeds, keeps only the arms with the most seeds."""
    if key not in sub:
        return pd.DataFrame()
    p = sub.pivot_table(index="source", columns="seed", values=key, aggfunc="first")
    if p.empty:
        return p
    common = p.dropna(axis=1)
    if common.shape[1] >= 2:
        return common
    n = p.notna().sum(axis=1)
    return p[n == n.max()].dropna(axis=1)


def icc(M: pd.DataFrame) -> float:
    n, k = M.shape
    if n < 2 or k < 2:
        return math.nan
    msb = k * M.mean(axis=1).var(ddof=1)
    msw = M.var(axis=1, ddof=1).mean()
    den = msb + (k - 1) * msw
    return float((msb - msw) / den) if den > 0 else math.nan


def ranking(M: pd.DataFrame) -> dict:
    """Stability of 'lowest wins' over the seed columns of M (arms x seeds)."""
    n, m = M.shape
    if n < 2 or m < 1:
        return {}
    means = M.mean(axis=1).sort_values()
    win, ru = means.index[0], means.index[1]
    out = {"n_arms": n, "n_seeds": m, "winner": win, "runner_up": ru,
           "winner_same_in_seed": float((M.idxmin(axis=0) == win).mean())}
    if m >= 2:
        R = M.rank(axis=0).to_numpy()
        S = ((R.sum(axis=1) - R.sum(axis=1).mean()) ** 2).sum()
        out["kendall_w"] = float(12 * S / (m ** 2 * (n ** 3 - n)))
        d = (M.loc[ru] - M.loc[win]).to_numpy()
        sd = d.std(ddof=1)
        t = d.mean() / (sd / math.sqrt(m)) if sd > 0 else (math.inf if d.mean() > 0 else 0.0)
        out["gap_t"] = float(t)
        out["close_call"] = bool(t < T95.get(m - 1, 1.96))
    return out


def label(source: str) -> tuple[str, str, str]:
    """outputs/<root>/<cohort>/<name> -> (cohort, family, arm)."""
    cohort, name = source.split("/")[-2:]
    rest = name[len(cohort) + 1:] if name.startswith(cohort + "_") else name
    return cohort, rest.split("_")[0], rest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="experiments/holdout_runs.tsv")
    ap.add_argument("--tail", default="", help="score-file tail, e.g. _T0.3_c0.01 (default: T=1)")
    ap.add_argument("--base", default=str(ROOT), help="directory the manifest paths are relative to")
    ap.add_argument("--out", default="outputs/holdout/_aggregate")
    ap.add_argument("--worst", type=int, default=12)
    args = ap.parse_args()
    base = Path(args.base)

    df = load(base / args.manifest, base, args.tail)
    if df.empty:
        print("no held-out test scores found yet -- nothing to compare. Pull them with\n"
              "  ./sync_from_dsi.sh --root outputs/holdout --scores-only")
        return
    lab = {s: label(s) for s in df["source"].unique()}
    df["cohort"] = df["source"].map(lambda s: lab[s][0])
    df["family"] = df["source"].map(lambda s: lab[s][1])
    n_seeds = df["seed"].nunique()

    print(f"held-out seed consistency  (scores{args.tail or ' at T=1'}; {n_seeds} seeds seen)\n")
    cells = df.groupby("source")
    for key in ("gen_bray_curtis", "gen_cov_offdiag", "gen_mmd2_clr"):
        if key in df:
            k = cells[key].count()
            print(f"  {METRICS[key]:<14} {int((k == n_seeds).sum()):>4}/{len(k)} cells with all "
                  f"{n_seeds} seeds scored, {int(((k > 0) & (k < n_seeds)).sum())} partial")

    # one row per (table, cell): a cell feeds every table its tags name
    tagged = df.assign(tag=df["tags"].str.split(",")).explode("tag")
    tagged = tagged[~tagged["tag"].str.startswith("temp_")]

    # 1. seed noise
    print("\n1. Seed noise per metric (ICC = share of variance due to the model arm, not the seed)")
    print(f"   {'metric':<20}{'cells':>6}{'median CV':>11}{'ICC families':>14}{'ICC within family':>19}")
    for key in METRICS:
        if key not in df:
            continue
        g = cells[key].agg(["mean", "std", "count"])
        g = g[g["count"] >= 2]
        cv = (g["std"] / g["mean"].abs()).replace(np.inf, np.nan).median()
        fam = [icc(M) for _, sub in tagged.groupby(["tag", "cohort"])
               for M in [family_matrix(sub, key)] if not M.empty]
        wit = [icc(matrix(sub, key)) for _, sub in tagged.groupby(["tag", "cohort", "family"])]
        print(f"   {key:<20}{len(g):>6}{cv:>11.3f}{np.nanmedian(fam) if fam else math.nan:>14.3f}"
              f"{np.nanmedian(wit) if wit else math.nan:>19.3f}")

    # 2. ranking stability on the selection score
    groups = []
    for (tag, cohort), sub in tagged.groupby(["tag", "cohort"]):
        M = family_matrix(sub, SELECT)
        r = ranking(M)
        if r:
            ins = family_in_sample(sub, base, args.tail)
            r.update(level="families", tag=tag, cohort=cohort, family="",
                     in_sample_winner=ins,
                     same_as_in_sample=(ins == r["winner"]) if ins else None)
            groups.append(r)
        for fam, fsub in sub.groupby("family"):
            M = matrix(fsub, SELECT)
            r = ranking(M)
            if not r:
                continue
            ins = pd.Series({s: in_sample(s, base, args.tail) for s in M.index}).dropna()
            ins_win = ins.idxmin() if len(ins) == len(M) else None
            r.update(level="within family", tag=tag, cohort=cohort, family=fam,
                     winner=lab[r["winner"]][2], runner_up=lab[r["runner_up"]][2],
                     in_sample_winner=lab[ins_win][2] if ins_win else None,
                     same_as_in_sample=(ins_win == M.mean(axis=1).idxmin()) if ins_win else None)
            groups.append(r)
    G = pd.DataFrame(groups)

    print(f"\n2. Which arm wins on prior Bray-Curtis (lower is better), seed by seed")
    print(f"   {'level / table':<24}{'groups':>7}{'winner same':>13}{'Kendall W':>11}"
          f"{'close calls':>13}{'same as in-sample':>19}")

    def line(name: str, S: pd.DataFrame) -> None:
        cc = S["close_call"].dropna() if "close_call" in S else pd.Series(dtype=bool)
        si = S["same_as_in_sample"].dropna()
        w = S["kendall_w"].median() if "kendall_w" in S else math.nan
        print(f"   {name:<24}{len(S):>7}{S['winner_same_in_seed'].mean():>13.0%}{w:>11.2f}"
              f"{f'{int(cc.sum())}/{len(cc)}':>13}"
              f"{(f'{int(si.sum())}/{len(si)}' if len(si) else '-'):>19}")

    for lvl in ("families", "within family"):
        S = G[G["level"] == lvl]
        if S.empty:
            continue
        line(lvl + ", all tables", S)
        for tag, T in S.groupby("tag"):
            line("  " + tag, T)
    print("   (winner same = share of seeds whose own winner is the seed-mean winner;\n"
          "    close call = runner-up within seed noise of the winner, paired t < 95% critical)")

    W = G[G["level"] == "within family"].copy()
    if len(W) and "gap_t" in W:
        W = W.sort_values(["winner_same_in_seed", "gap_t"]).head(args.worst)
        print(f"\n3. Least settled within-family picks (lowest winner agreement first)")
        for r in W.itertuples():
            print(f"   {r.tag:<12} {r.cohort:<20} {r.family:<8} {r.winner:<32} vs {r.runner_up:<32}"
                  f" same in {r.winner_same_in_seed:.0%} of seeds, t={r.gap_t:.2f}")

    out = base / args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"seed_consistency{args.tail}.csv"
    G.to_csv(path, index=False)
    print(f"\nper-group detail: {path.relative_to(base) if path.is_relative_to(base) else path}")


def family_matrix(sub: pd.DataFrame, key: str) -> pd.DataFrame:
    """Families x seeds: each family at its seed-mean-best arm on SELECT."""
    rows = {}
    for fam, fsub in sub.groupby("family"):
        sel = matrix(fsub, SELECT)
        if sel.empty:
            continue
        best = sel.mean(axis=1).idxmin()
        M = matrix(fsub[fsub["source"] == best], key)
        if not M.empty:
            rows[fam] = M.iloc[0]
    if len(rows) < 2:
        return pd.DataFrame()
    return pd.DataFrame(rows).T.dropna(axis=1)


def family_in_sample(sub: pd.DataFrame, base: Path, tail: str) -> str | None:
    """Winning family in the in-sample scores, each family at its in-sample-best arm."""
    best = {}
    for fam, fsub in sub.groupby("family"):
        vals = [in_sample(s, base, tail) for s in fsub["source"].unique()]
        if vals and not any(math.isnan(v) for v in vals):
            best[fam] = min(vals)
    return min(best, key=best.get) if len(best) >= 2 else None


if __name__ == "__main__":
    main()
